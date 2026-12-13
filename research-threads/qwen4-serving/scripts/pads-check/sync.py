# Does tolist() on left_padding wait for GPU work already in flight?
import time, statistics
import mlx.core as mx

def heavy():
    x = mx.random.normal((3072, 3072))
    for _ in range(40):
        x = (x @ x) * 1e-3
    return x

t = time.perf_counter(); mx.eval(heavy()); alone = (time.perf_counter() - t) * 1e3
print(f"in-flight work alone: {alone:.0f} ms")

def ready():
    a = mx.arange(8); mx.eval(a); return a

def lazy_after_inplace():
    a = mx.arange(8); mx.eval(a); a += mx.ones((8,), mx.int32); return a

for name, make in (("evaluated array", ready), ("pending += (not yet evaluated)", lazy_after_inplace)):
    ms = []
    for _ in range(7):
        a = make(); h = heavy(); mx.async_eval(h)
        t = time.perf_counter(); a.tolist(); ms.append((time.perf_counter() - t) * 1e3)
        mx.eval(h)
    print(f"tolist on {name:32s} median {statistics.median(ms):8.3f} ms  max {max(ms):8.3f} ms")
