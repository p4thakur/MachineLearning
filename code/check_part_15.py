# Asserts every number spoken in script/part-15-backpropagation.txt.
import numpy as np, io, contextlib
x = np.array([0, 1]); W1 = np.ones((2, 2)); b1 = np.array([0., -1.]); W2 = np.array([3., -2.])
s = x @ W1 + b1; h = np.maximum(0, s); y = h @ W2
assert s.tolist() == [1, 0] and h.tolist() == [1, 0] and y == 3
dy = y - 1; assert dy == 2
dW2 = dy * h; assert dW2.tolist() == [2, 0]
dh = dy * W2; assert dh.tolist() == [6, -4]
assert (s > 0).tolist() == [True, False]
ds = dh * (s > 0); assert ds.tolist() == [6, 0]
dW1 = np.outer(x, ds); assert dW1.tolist() == [[0, 0], [6, 0]]
nW1 = W1 - 0.05 * dW1; nb1 = b1 - 0.05 * ds; nW2 = W2 - 0.05 * dW2
assert np.allclose(nW1, [[1, 1], [0.7, 1]]) and np.allclose(nb1, [-0.3, -1]) and np.allclose(nW2, [2.9, -2])
ns = x @ nW1 + nb1; assert np.allclose(ns, [0.4, 0])
assert round(float(np.maximum(0, ns) @ nW2), 2) == 1.16
assert abs(1.16 - 1) < abs(3 - 1)   # error 2 -> 0.16
assert round(0.4 * 2.9, 2) == 1.16
out = io.StringIO()
with contextlib.redirect_stdout(out):
    exec(open('code/part-15-backpropagation.py').read())
assert out.getvalue() == "3.0\n1.16\n", out.getvalue()
assert len(open('code/part-15-backpropagation.py').read().strip().split('\n')) == 16
print("all checks pass")
