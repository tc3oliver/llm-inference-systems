"""Pure-Python accounting for the module-timing profiler (no mlx import).

A *frame* is one call of a wrapped module. Each frame's inclusive time is its
own wall time between the two syncs; its exclusive time is the inclusive time
minus the inclusive time of its directly wrapped children, so glue between
children (and any lazy work that was forced inside the parent) lands on the
parent. Exclusive times therefore sum to the root's inclusive time.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# First match wins. Names are relative to the language model
# (``model.layers.3.mlp.gate``). ``None`` means "do not wrap".
_RULES: tuple[tuple[str, str | None], ...] = (
    (r"^mtp$", "mtp_head"),
    (r"^$", "total"),
    (r"^model$", "backbone"),
    (r"^lm_head$", "lm_head"),
    (r"^model\.embed_tokens$", "embedding"),
    (r"^model\.hyper_connection_mixer$", "hc_final_mixer"),
    (r"^model\.layers\.\d+$", "layer_glue"),
    (r"^model\.layers\.\d+\.ple\.ple_embedding$", "ple_ngram_lookup"),
    (r"^model\.layers\.\d+\.ple$", "ple_layer"),
    (r"^model\.layers\.\d+\.attn_hyper_connection$", "hc_attn"),
    (r"^model\.layers\.\d+\.mlp_hyper_connection$", "hc_mlp"),
    (r"^model\.layers\.\d+\.linear_attn$", "gdn"),
    (r"^model\.layers\.\d+\.self_attn$", "qsa_attention"),
    (r"^model\.layers\.\d+\.self_attn\.indexer$", "qsa_indexer"),
    (r"^model\.layers\.\d+\.mlp$", "moe_block"),
    (r"^model\.layers\.\d+\.mlp\.gate$", "router"),
    (r"^model\.layers\.\d+\.mlp\.switch_mlp$", "routed_experts"),
    (r"^model\.layers\.\d+\.mlp\.shared_expert$", "shared_expert"),
    (r"^model\.layers\.\d+\.mlp\.shared_expert_gate$", "shared_expert"),
)
_COMPILED = tuple((re.compile(p), c) for p, c in _RULES)

# What each component's exclusive time contains besides the module itself.
EXCLUSIVE_MEANS = {
    "total": "LanguageModel glue: logits output wrapping, position bookkeeping",
    "backbone": "mask creation, HC stream tiling",
    "layer_glue": "deferred HC residual write, PLE residual add, layer plumbing",
    "moe_block": "top-k/softmax, expert-index sort/gather, shared-expert gate multiply, combine",
    "qsa_attention": "q/k/v/o projections, rope, cache update, SDPA (everything but the indexer)",
    "mtp_head": "MTP fc/pre-norm glue and anything not inside a wrapped mtp_* child",
    "gdn": "all GDN work: projections, conv, recurrence, norm-gate (no children are wrapped)",
    "ple_layer": "PLE key/value projections, short conv, norms (excluding the table lookup)",
}


def classify(name: str) -> str | None:
    """Component label for a module path, or None if it should not be wrapped.

    The MTP head reuses the decoder-layer module types; its submodules are
    classified like the backbone's and labelled ``mtp_<component>``.
    """
    if name.startswith("mtp."):
        inner = classify("model." + name[len("mtp."):])
        return None if inner in (None, "backbone", "total") else f"mtp_{inner}"
    for rx, comp in _COMPILED:
        if rx.match(name):
            return comp
    return None


def pattern_of(name: str) -> str:
    """Collapse layer indices so 40 layers of one module read as one row."""
    return re.sub(r"\.\d+(?=\.|$)", ".*", name)


@dataclass
class Stat:
    calls: int = 0
    incl_ns: int = 0
    excl_ns: int = 0
    classes: set = field(default_factory=set)


class Recorder:
    """Accumulates frames. ``enter``/``exit`` bracket one wrapped call."""

    def __init__(self):
        self.by_component: dict[str, Stat] = {}
        self.by_module: dict[str, Stat] = {}
        self.by_layer: dict[tuple[int, str], int] = {}
        self._stack: list[list[int]] = []  # [child_incl_ns_accumulator]

    def enter(self):
        self._stack.append([0])

    def exit(self, module: str, comp: str, cls: str, incl_ns: int):
        child_ns = self._stack.pop()[0]
        excl = incl_ns - child_ns
        if self._stack:
            self._stack[-1][0] += incl_ns
        for table, key in ((self.by_component, comp), (self.by_module, module)):
            s = table.setdefault(key, Stat())
            s.calls += 1
            s.incl_ns += incl_ns
            s.excl_ns += excl
            s.classes.add(cls)
        m = re.match(r"^model\.layers\.(\d+)\.", module + ".")
        if m:
            k = (int(m.group(1)), comp)
            self.by_layer[k] = self.by_layer.get(k, 0) + excl

    def depth(self) -> int:
        return len(self._stack)


def summarize(rec: Recorder, passes: int, registered: dict[str, str], tokens_per_pass: int,
              scope=None) -> dict:
    """JSON-ready breakdown. ``registered`` maps module name -> component."""
    total = rec.by_component.get("total") or rec.by_component.get("mtp_head")
    root_ns = total.incl_ns if total else sum(s.excl_ns for s in rec.by_component.values())
    comps = {}
    for comp, s in sorted(rec.by_component.items(), key=lambda kv: -kv[1].excl_ns):
        entry = {
            "calls_per_pass": s.calls / passes,
            "incl_ms_per_pass": s.incl_ns / passes / 1e6,
            "excl_ms_per_pass": s.excl_ns / passes / 1e6,
            "excl_share": (s.excl_ns / root_ns) if root_ns else None,
            "classes": sorted(s.classes),
        }
        if comp in EXCLUSIVE_MEANS:
            entry["exclusive_includes"] = EXCLUSIVE_MEANS[comp]
        comps[comp] = entry
    never = {}
    for name, comp in registered.items():
        if scope is not None and comp not in scope:
            continue
        if name not in rec.by_module:
            never.setdefault((pattern_of(name), comp), 0)
            never[(pattern_of(name), comp)] += 1
    return {
        "passes": passes,
        "tokens_per_pass": tokens_per_pass,
        "wall_ms_per_pass": root_ns / passes / 1e6,
        "components": comps,
        "never_called": [
            {"module": p, "component": c, "count": n,
             "meaning": "registered but not invoked via __call__: bypassed or fused into its parent"}
            for (p, c), n in sorted(never.items())
        ],
        "exclusive_sums_to_total": (
            abs(sum(s.excl_ns for s in rec.by_component.values()) - root_ns) <= max(1, root_ns * 1e-9)
            if rec.by_component.get("total") else None
        ),
    }
