# Asserts every number spoken in script/part-18-mini-batches.txt.
import numpy as np, io, contextlib
X = np.arange(8.) / 4
y = 2 * X + 1
assert len(X) == 8 and X[0] == 0 and X[1] == 0.25 and X[-1] == 1.75
assert (y == 2 * X + 1).all()
assert round(((0 - y) ** 2).mean(), 2) == 8.88
rng = np.random.default_rng(0)
order = rng.permutation(8)
assert order[:2].tolist() == [2, 4]            # "rows two and four"
k = order[:2]; err = 0 * X[k] + 0 - y[k]
assert err.tolist() == [-2, -3]
assert (err * X[k]).mean() == -2 and err.mean() == -2.5
assert 0 - 0.1 * (err * X[k]).mean() == 0.2 and 0 - 0.1 * err.mean() == 0.25
res = {}; steps = {}
for bs in (8, 2):
    rng = np.random.default_rng(0); w = b = 0.; n = 0
    for e in range(5):
        o = rng.permutation(8)
        for i in range(0, 8, bs):
            k = o[i:i + bs]; er = w * X[k] + b - y[k]
            w -= 0.1 * (er * X[k]).mean(); b -= 0.1 * er.mean(); n += 1
    res[bs] = round(((w * X + b - y) ** 2).mean(), 2); steps[bs] = n
assert steps == {8: 5, 2: 20} and 8 // 2 == 4
assert res == {8: 1.1, 2: 0.04}, res
out = io.StringIO()
with contextlib.redirect_stdout(out):
    exec(open('code/part-18-mini-batches.py').read())
assert out.getvalue() == "8 1.1\n2 0.04\n", out.getvalue()
assert len(open('code/part-18-mini-batches.py').read().strip().split('\n')) == 14
print("all checks pass")
