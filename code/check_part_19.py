# Asserts every number spoken in script/part-19-momentum-adam.txt.
import numpy as np, io, contextlib
H = np.array([1., 20.])
loss = lambda p: (p ** 2 * H).sum() / 2
p0 = np.array([10., 1.]); assert loss(p0) == 60
assert (H * p0).tolist() == [10., 20.]
# plain
p = p0 - 0.09 * (H * p0); assert np.allclose(p, [9.1, -0.8])
p2 = p - 0.09 * (H * p); assert np.allclose(p2, [8.281, 0.64]) and p[1] < 0 < p2[1]
# momentum
d = H * p0; v = d.copy(); pm = p0 - 0.04 * v; assert np.allclose(pm, [9.6, 0.2])
d2 = H * pm; v2 = 0.7 * v + d2; assert abs(d2[0] - 9.6) < 1e-9 and abs(v2[0] - 16.6) < 1e-9 and v2[0] > d2[0]
# adam
v = 0.3 * d; s = 0.001 * d ** 2
st = v / (1 - 0.7) / (np.sqrt(s / (1 - 0.999)) + 1e-8)
assert np.allclose(st, [1, 1], atol=1e-6)
pa = p0 - 0.8 * st; assert np.allclose(pa, [9.2, 0.2], atol=1e-6)
out = io.StringIO()
with contextlib.redirect_stdout(out):
    exec(open('code/part-19-momentum-adam.py').read())
assert out.getvalue() == "plain 1.15\nmomentum 0.0\nadam 0.01\n", out.getvalue()
assert len(open('code/part-19-momentum-adam.py').read().strip().split('\n')) == 16
print("all checks pass")
