# Can MLX differentiate w.r.t. scales/biases of quantized matmul and gather_qmm (tiny shapes)?
import mlx.core as mx, mlx.nn as nn
from mlx.utils import tree_flatten
def check(name, f):
    try:
        g = f(); mx.eval(g); print(name, "OK grad norm", float(mx.sqrt(sum((v**2).sum() for _, v in tree_flatten(g)))))
    except Exception as e:
        print(name, "FAIL", type(e).__name__, str(e)[:160])
mx.random.seed(0)
ql = nn.QuantizedLinear(256, 128, bits=4, group_size=64)
x = mx.random.normal((2, 8, 256))
def f1(p): ql.update(p); return (ql(x)**2).mean()
check("QuantizedLinear scales/biases", lambda: mx.grad(f1)({"scales": ql.scales, "biases": ql.biases}))
from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwitchLinear
sl = SwitchLinear(256, 128, 8).to_quantized(group_size=64, bits=4) if hasattr(SwitchLinear,'to_quantized') else None
idx = mx.array([[[1, 3], [2, 5]]*4]*2)
xs = mx.random.normal((2, 8, 1, 1, 256))
def f2(p): sl.update(p); return (sl(xs, idx)**2).mean()
check("QuantizedSwitchLinear scales/biases", lambda: mx.grad(f2)({"scales": sl.scales, "biases": sl.biases}))
def f3(p): sl.update(p); return (sl(xs, idx)**2).mean()
check("QuantizedSwitchLinear wrt x", lambda: {"x": mx.grad(lambda x_: (sl(x_, idx)**2).mean())(xs)})
