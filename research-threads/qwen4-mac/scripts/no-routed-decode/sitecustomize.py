"""Control arm: load oMLX unchanged, then set the routed-decode patch's own _DISABLED flag on import.

Leaves the fused router on, so a stock affine checkpoint runs the same composed MoE block that oQh layers fall back to.
Activated only when this directory is on PYTHONPATH.
"""
import importlib.abc, importlib.util, sys

_TARGET = "omlx.patches.qwen35_moe_routed_decode"


class _Hook(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != _TARGET:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        sys.meta_path.insert(0, self)
        loader = spec.loader
        orig = loader.exec_module

        def exec_module(module):
            orig(module)
            module._DISABLED = True
            print("control: qwen35_moe_routed_decode disabled", file=sys.stderr, flush=True)

        loader.exec_module = exec_module
        return spec


sys.meta_path.insert(0, _Hook())
