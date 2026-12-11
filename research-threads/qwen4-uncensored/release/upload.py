"""Upload the uncensored release model directory and its README to Hugging Face, then check the remote bytes.

Refuses unless --publish is given, the README has no unfilled [[SLOT]] or {{PLACEHOLDER}} and no "not measured", and every file in the
directory matches its line in SHA256SUMS. After the upload it compares the sha256 of every LFS file on the Hub (and
the git blob id of every small file) with the local copy. The token is read by huggingface_hub (HF_TOKEN or the
cached login) and never printed.

Needs huggingface_hub:
  uv run --with huggingface_hub python upload.py MODEL_DIR --readme README.md --publish
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

REPO = "tc3oliver/Qwen4-35B-A3B-Uncensored-oQ4e-d5g32"
SKIP = {".DS_Store"}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def git_blob(p: Path) -> str:
    data = p.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def manifest(folder: Path) -> dict[str, str]:
    out = {}
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        digest, _, name = line.partition("  ")
        out[name.removeprefix("./")] = digest
    return out


def check(folder: Path, readme: Path) -> list[str]:
    """Reasons nothing may be uploaded; empty means clear."""
    problems = []
    if not (folder / "SHA256SUMS").exists():
        return ["SHA256SUMS missing"]
    if not readme.exists():
        return ["README missing"]
    text = readme.read_text()
    if "[[SLOT" in text or "{{" in text:
        problems.append("README still has an unfilled [[SLOT]] or {{PLACEHOLDER}}")
    if "not measured" in text.lower():
        problems.append("README contains 'not measured'")
    for f in [readme] + [p for p in folder.rglob("*") if p.is_file() and p.suffix not in (".safetensors", ".model", ".npz") and p.name != "SHA256SUMS"]:
        try:
            body = f.read_text()
        except UnicodeDecodeError:
            continue
        if "/Users/" in body or "/Volumes/" in body:
            problems.append(f"absolute machine path in {f.name}")
    sums = manifest(folder)
    files = {str(f.relative_to(folder)) for f in folder.rglob("*") if f.is_file() and f.name not in SKIP and f.name != "SHA256SUMS"}
    problems += [f"not in SHA256SUMS: {n}" for n in sorted(files - set(sums))]
    problems += [f"listed but missing: {n}" for n in sorted(set(sums) - files)]
    problems += [f"checksum mismatch: {n}" for n in sorted(files & set(sums)) if sha256(folder / n) != sums[n]]
    problems += [f"secret-looking file: {f.name}" for f in folder.rglob(".env*")]
    return problems


def verify_remote(api, repo: str, folder: Path) -> list[str]:
    info = api.model_info(repo, files_metadata=True)
    remote = {s.rfilename: s for s in info.siblings}
    bad = []
    for f in sorted(p for p in folder.rglob("*") if p.is_file() and p.name not in SKIP):
        name = str(f.relative_to(folder))
        s = remote.get(name)
        if s is None:
            bad.append(f"missing on the Hub: {name}")
        elif s.lfs is not None:
            if s.lfs.sha256 != sha256(f):
                bad.append(f"sha256 differs: {name}")
        elif s.blob_id != git_blob(f):
            bad.append(f"blob id differs: {name}")
    return bad


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--readme", type=Path, required=True)
    p.add_argument("--repo", default=REPO)
    p.add_argument("--publish", action="store_true")
    a = p.parse_args(argv)
    problems = check(a.folder, a.readme)
    if problems:
        print("refusing to upload:", *problems, sep="\n  ")
        return 1
    if not a.publish:
        print("checks passed; dry run, pass --publish to upload")
        return 0
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(a.repo, private=False, exist_ok=True)
    api.upload_folder(folder_path=str(a.folder), repo_id=a.repo, ignore_patterns=[".DS_Store"])
    api.upload_file(path_or_fileobj=str(a.readme), path_in_repo="README.md", repo_id=a.repo)
    bad = verify_remote(api, a.repo, a.folder)
    if bad:
        print("remote check failed:", *bad, sep="\n  ")
        return 1
    print(f"uploaded to {a.repo}; remote checksums match SHA256SUMS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
