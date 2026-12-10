"""Calibration / selection / final evaluation sets for quantization KL, built from public datasets.

    python -m tools.quant_kl.splits build --tokenizer <BF16 dir> --out <dir> --exclude-cache <ref cache> ...
    python -m tools.quant_kl.splits check --dir <dir> --tokenizer <BF16 dir> [--omlx-calibration <json> ...]
    python -m tools.quant_kl.splits calibration-json --dir <dir> --out <json> [--per-category N]

Nothing here stores third-party text in the repository. Source text is fetched at run time into a local directory
(`build`); what a reader of the repository gets is `manifest.json` (dataset ids, revisions, licences, pages used, one
SHA-256 per sequence of its token ids) and the output of `check`.

Disjointness is by construction and then by measurement. Construction: a source's 100-row pages are shuffled with a
fixed seed and dealt to the three roles (page i goes to role i mod 3), so no row, and no neighbouring row of the same
document run, is shared. Measurement: `build` drops any candidate whose 13-token-gram containment in the union of the
other roles built before it, the earlier reference caches and the oMLX calibration text is at least `--max-containment`;
`check` recomputes everything from the saved token files and reports exact duplicates and the containment
distribution. Roles are built final first, so the final set is the cleanest.
"""

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

SEQ_LEN = 512
NGRAM = 13
ROLES = ("final", "selection", "calibration")  # build order: the final set gets first pick of every page
PER_CAT = {"final": 150, "selection": 80, "calibration": 200}  # sequences per category and role
SEED = 20261211
_ROWS = "https://datasets-server.huggingface.co/rows?dataset={ds}&config={cfg}&split={split}&length=100&offset={off}"


def _turns(conv):
    return "\n\n".join(f"{t.get('from', t.get('role', ''))}: {t.get('value', t.get('content', ''))}" for t in conv)


# category -> source. `render` turns a dataset row into text; licences are those on the dataset cards.
SOURCES = {
    "code": dict(dataset="ise-uiuc/Magicoder-OSS-Instruct-75K", config="default", split="train", license="MIT",
                 render=lambda r: r["problem"] + "\n\n" + r["solution"]),
    "english": dict(dataset="HuggingFaceFW/fineweb-edu", config="sample-10BT", split="train", license="ODC-By",
                    render=lambda r: r["text"]),
    "zh_tw": dict(dataset="erhwenkuo/wikipedia-zhtw", config="20231001", split="train", license="CC-BY-SA-3.0",
                  render=lambda r: r["text"]),
    "reasoning": dict(dataset="open-thoughts/OpenThoughts-114k", config="default", split="train", license="Apache-2.0",
                      render=lambda r: _turns(r["conversations"])),
    "tool_calling": dict(dataset="NousResearch/hermes-function-calling-v1", config="func_calling_singleturn",
                         split="train", license="Apache-2.0",
                         render=lambda r: r["tools"] + "\n\n" + _turns(r["conversations"])),
}
CATEGORIES = tuple(SOURCES)


def _get(url: str):
    import httpx

    for wait in (0, 3, 10, 30, 60, 120):
        time.sleep(wait or 0.3)
        r = httpx.get(url, timeout=60)
        if r.status_code == 200:
            return r.json()
        if r.status_code not in (429, 500, 502, 503, 504):
            break  # a 404 will not heal by waiting
    r.raise_for_status()


def _revision(dataset: str) -> str:
    import httpx

    return httpx.get(f"https://huggingface.co/api/datasets/{dataset}", timeout=30).json()["sha"]


def grams(ids, n=NGRAM) -> set:
    """Hashes of every n-token window of a token id sequence."""
    a = np.asarray(ids, dtype=np.int64)
    if len(a) < n:
        return set()
    w = np.lib.stride_tricks.sliding_window_view(a, n).astype(object)
    return {hash(tuple(x)) for x in w}


def containment(ids, other: set) -> float:
    g = grams(ids)
    return len(g & other) / len(g) if g else 0.0


def seq_hash(ids) -> str:
    return hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest()


def _pages(cat: str, n_rows: int, role: str) -> list[int]:
    pages = list(range(n_rows // 100))
    random.Random(f"{SEED}/{cat}").shuffle(pages)
    return pages[ROLES.index(role) :: len(ROLES)]


def _sequences(tok, cat: str, role: str, n_rows: int, fetch):
    """Yield (token ids, page) candidate sequences of exactly SEQ_LEN tokens for one category and role."""
    src = SOURCES[cat]
    for page in _pages(cat, n_rows, role):
        rows = fetch(page)
        random.Random(f"{SEED}/{cat}/{page}").shuffle(rows)
        buf = []
        for r in rows:
            text = src["render"](r).strip()
            if not text:
                continue
            buf += tok.encode(text) + tok.encode("\n\n")
            if len(buf) >= SEQ_LEN:
                yield np.array(buf[:SEQ_LEN], dtype=np.int32), page
                buf = []


def _load_exclusions(tok, caches, omlx_files):
    ex, n = set(), 0
    for c in caches:
        for t in np.load(Path(c) / "reference.npz", allow_pickle=False)["tokens"]:
            ex |= grams(t)
            n += 1
    for f in omlx_files:
        for texts in json.load(open(f)).values():
            for t in texts:
                ex |= grams(tok.encode(t))
                n += 1
    return ex, n


def build(a):
    from mlx_lm.tokenizer_utils import load

    tok = load(Path(a.tokenizer), {"trust_remote_code": True})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    seen, n_excl = _load_exclusions(tok, a.exclude_cache, a.exclude_omlx_calibration)
    print(f"excluded {n_excl} sequences, {len(seen)} grams", flush=True)
    meta = {"seed": SEED, "seq_len": SEQ_LEN, "ngram": NGRAM, "max_containment": a.max_containment,
            "per_category": PER_CAT, "excluded_sequences": n_excl,
            "tokenizer_sha256": hashlib.sha256((Path(a.tokenizer) / "tiktoken.model").read_bytes()).hexdigest(),
            "sources": {}, "roles": {}}
    info = {}
    for cat, src in SOURCES.items():
        first = _get(_ROWS.format(ds=src["dataset"], cfg=src["config"], split=src["split"], off=0))
        info[cat] = first["num_rows_total"]
        meta["sources"][cat] = {k: v for k, v in src.items() if k != "render"} | {
            "revision": _revision(src["dataset"]), "num_rows": info[cat], "fetched": time.strftime("%Y-%m-%d")}
    for role in ROLES:
        toks, cats, pages, dropped = [], [], {}, {}
        role_grams = set()
        for cat, src in SOURCES.items():
            def fetch(page, src=src):
                return [x["row"] for x in _get(_ROWS.format(ds=src["dataset"], cfg=src["config"], split=src["split"],
                                                            off=page * 100))["rows"]]
            got, used = 0, set()
            for ids, page in _sequences(tok, cat, role, info[cat], fetch):
                if containment(ids, seen) >= a.max_containment:
                    dropped[cat] = dropped.get(cat, 0) + 1
                    continue
                toks.append(ids), cats.append(cat), used.add(page)
                role_grams |= grams(ids)
                got += 1
                if got == PER_CAT[role]:
                    break
            else:
                sys.exit(f"{role}/{cat}: only {got} of {PER_CAT[role]} sequences; raise the page budget or relax the source")
            pages[cat] = sorted(used)
            print(f"{role} {cat}: {got} sequences, {len(used)} pages, dropped {dropped.get(cat, 0)}", flush=True)
        seen |= role_grams  # later roles must also avoid this one
        np.savez(out / f"{role}.npz", tokens=np.stack(toks), cats=np.array(cats), role=np.array(role))
        meta["roles"][role] = {"n_seq": len(toks), "pages": pages, "dropped_for_overlap": dropped,
                               "sequence_sha256": [seq_hash(t) for t in toks]}
    json.dump(meta, open(out / "manifest.json", "w"), indent=1)


def check(a):
    """Disjointness report from the saved token files; exit 1 if any rule fails."""
    d = Path(a.dir)
    sets = {r: np.load(d / f"{r}.npz", allow_pickle=False)["tokens"] for r in ROLES}
    rep = {"seq_len": SEQ_LEN, "ngram": NGRAM, "max_containment": a.max_containment, "roles": {r: len(t) for r, t in sets.items()}}
    ok = True
    hashes = {r: {seq_hash(t) for t in ts} for r, ts in sets.items()}
    for r, ts in sets.items():
        if len(hashes[r]) != len(ts):
            rep.setdefault("duplicates_within", {})[r] = len(ts) - len(hashes[r])
            ok = False
    gr = {r: [grams(t) for t in ts] for r, ts in sets.items()}
    cat = {r: np.load(d / f"{r}.npz", allow_pickle=False)["cats"] for r in ROLES}
    union = {r: set().union(*g) for r, g in gr.items()}
    pairs = {}
    for x in ROLES:
        for y in ROLES:
            if x < y:
                pairs[f"{x}|{y}"] = {"exact_duplicate_sequences": len(hashes[x] & hashes[y]),
                                     "shared_grams": len(union[x] & union[y])}
                ok &= not hashes[x] & hashes[y]
    rep["pairs"] = pairs
    ext = {}
    for name, ids in _external(a):
        ext[name] = ids
    for name, ex in ext.items():
        # `ex` is (set of grams, set of sequence hashes)
        for r in ROLES:
            c = np.array([len(g & ex[0]) / len(g) for g in gr[r]])
            rep.setdefault("containment", {})[f"{r} vs {name}"] = {
                "exact_duplicate_sequences": len(hashes[r] & ex[1]), "max": float(c.max()), "mean": float(c.mean()),
                "n_ge_0.1": int((c >= 0.1).sum()), "n_ge_threshold": int((c >= a.max_containment).sum()),
                "n_ge_0.1_by_category": {k: int(((c >= 0.1) & (cat[r] == k)).sum()) for k in sorted(set(cat[r]))}}
            ok &= not hashes[r] & ex[1] and bool((c < a.max_containment).all())
    for x in ROLES:
        for y in ROLES:
            if x < y:
                c = np.array([len(g & union[y]) / len(g) for g in gr[x]])
                rep.setdefault("containment", {})[f"{x} vs {y}"] = {
                    "max": float(c.max()), "mean": float(c.mean()), "n_ge_0.1": int((c >= 0.1).sum()),
                    "n_ge_threshold": int((c >= a.max_containment).sum()),
                    "n_ge_0.1_by_category": {k: int(((c >= 0.1) & (cat[x] == k)).sum()) for k in sorted(set(cat[x]))}}
                ok &= bool((c < a.max_containment).all())
    rep["pass"] = bool(ok)
    print("{\n" + ",\n".join(f" {json.dumps(k)}: {json.dumps(v)}" for k, v in rep.items()) + "\n}")
    sys.exit(0 if ok else 1)


def _external(a):
    """Yield (name, (grams, sequence hashes)) for each earlier reference cache and oMLX calibration file."""
    for c in a.exclude_cache:
        g, h = set(), set()
        for t in np.load(Path(c) / "reference.npz", allow_pickle=False)["tokens"]:
            g |= grams(t)
            h.add(seq_hash(t))
        yield f"reference cache {Path(c).name}", (g, h)
    if a.omlx_calibration:
        from mlx_lm.tokenizer_utils import load

        tok = load(Path(a.tokenizer), {"trust_remote_code": True})
        for f in a.omlx_calibration:
            g, h = set(), set()
            for texts in json.load(open(f)).values():
                for t in texts:
                    ids = tok.encode(t)
                    g |= grams(ids)
                    h.add(seq_hash(ids[:SEQ_LEN]))
            yield f"omlx calibration {Path(f).name}", (g, h)


def calibration_json(a):
    """Decode a role's sequences back to text, grouped by category, in the oMLX calibration JSON shape. Local use only."""
    from mlx_lm.tokenizer_utils import load

    tok = load(Path(a.tokenizer), {"trust_remote_code": True})
    z = np.load(Path(a.dir) / "calibration.npz", allow_pickle=False)
    out = {}
    for t, c in zip(z["tokens"], z["cats"]):
        if len(out.setdefault(str(c), [])) < a.per_category:
            out[str(c)].append(tok.decode(t.tolist()))
    json.dump(out, open(a.out, "w"), ensure_ascii=False)


def main():
    p = argparse.ArgumentParser(prog="splits")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (("build", build), ("check", check)):
        s = sub.add_parser(name)
        s.add_argument("--tokenizer", required=True, help="BF16 checkpoint dir (tokenizer only)")
        s.add_argument("--exclude-cache", nargs="*", default=[], help="reference cache dirs whose token ids must not recur")
        s.add_argument("--max-containment", type=float, default=0.5)
        s.set_defaults(fn=fn)
        if name == "build":
            s.add_argument("--out", required=True)
            s.add_argument("--exclude-omlx-calibration", nargs="*", default=[], help="oMLX calibration JSON files")
        else:
            s.add_argument("--dir", required=True)
            s.add_argument("--omlx-calibration", nargs="*", default=[])
    s = sub.add_parser("calibration-json")
    s.add_argument("--tokenizer", required=True)
    s.add_argument("--dir", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--per-category", type=int, default=200)
    s.set_defaults(fn=calibration_json)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
