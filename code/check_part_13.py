# Asserts every number spoken in script/part-13-activation-functions.txt.
import numpy as np, io, contextlib
z = np.array([-1, 3, -2, 1, -3, 5])
assert (z == np.array([-1, 3, -2, 1, -3, 5])).all()  # the six scores from part 12 (X @ w + b with w=(2,-1), b=-2)
X = np.array([[1,1],[5,5],[1,2],[4,5],[1,3],[6,5]]); assert ((X @ np.array([2,-1]) - 2) == z).all()
relu = lambda s: np.maximum(0, s)
sigmoid = lambda s: 1 / (1 + np.exp(-s))
assert relu(z).tolist() == [0, 3, 0, 1, 0, 5]
assert sigmoid(z).round(2).tolist() == [0.27, 0.95, 0.12, 0.73, 0.05, 0.99]
assert sigmoid(0) == 0.5
flat = 3 * (2 * z); bent = 3 * relu(2 * z)
assert flat.tolist() == [-6, 18, -12, 6, -18, 30] and (flat == 6 * z).all()
assert bent.tolist() == [0, 18, 0, 6, 0, 30]
out = io.StringIO()
with contextlib.redirect_stdout(out):
    exec(open('code/part-13-activation-functions.py').read())
assert out.getvalue() == "[0 3 0 1 0 5] [0.27 0.95 0.12 0.73 0.05 0.99]\n[ -6  18 -12   6 -18  30] [ 0 18  0  6  0 30]\n", out.getvalue()
assert len(open('code/part-13-activation-functions.py').read().strip().split('\n')) == 10
print("all checks pass")
