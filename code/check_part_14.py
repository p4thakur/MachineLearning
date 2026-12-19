# Asserts every number spoken in script/part-14-forward-pass.txt.
import numpy as np, io, contextlib
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
W1 = np.array([[1, 1], [1, 1]]); b1 = np.array([0, -1]); W2 = np.array([1, -2])
s = X @ W1 + b1; h = np.maximum(0, s); y = h @ W2
assert s.tolist() == [[0, -1], [1, 0], [1, 0], [2, 1]]
assert h.tolist() == [[0, 0], [1, 0], [1, 0], [2, 1]]
assert y.tolist() == [0, 1, 1, 0]                      # XOR
assert (X[3] @ W1).tolist() == [2, 2] and (X[3] @ W1 + b1).tolist() == [2, 1]   # "two plus zero is two, two minus one is one"
assert h[3] @ W2 == 2 * 1 + 1 * -2 == 0
assert (s @ W2).tolist() == [2, 1, 1, 0]               # without the bend: zero and zero would give two
assert (s[0] == [0, -1]).all() and h[0].tolist() == [0, 0]
out = io.StringIO()
with contextlib.redirect_stdout(out):
    exec(open('code/part-14-forward-pass.py').read())
assert out.getvalue() == "[[0, 0], [1, 0], [1, 0], [2, 1]]\n[0 1 1 0]\n", out.getvalue()
assert len(open('code/part-14-forward-pass.py').read().strip().split('\n')) == 10
print("all checks pass")
