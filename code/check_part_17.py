# Asserts every number spoken in script/part-17-softmax.txt.
import numpy as np, io, contextlib, warnings
z = np.array([2., 1., 0.])
e = np.exp(z)
assert np.round(e, 2).tolist() == [7.39, 2.72, 1.0]
assert round(e.sum(), 2) == 11.11
p = e / e.sum()
assert np.round(p, 2).tolist() == [0.67, 0.24, 0.09]
assert p.sum() == 1.0 and p.argmax() == 0
assert round(p.sum() * 100) == 100
# raw scores do not add to one (they add to three); exp makes them positive
assert z.sum() == 3
# the naive way breaks on big scores
big = np.array([1002., 1001., 1000.])
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    assert np.isinf(np.exp(big)).all() and np.isnan(np.exp(big) / np.exp(big).sum()).all()
assert (big - big.max()).tolist() == [0, -1, -2]
e2 = np.exp(big - big.max()); assert np.round(e2 / e2.sum(), 2).tolist() == [0.67, 0.24, 0.09]
# same answer as the small scores: shifting every score changes nothing
assert np.allclose(e2 / e2.sum(), p)
# bird scores 0 but still gets nine percent
assert round(p[2] * 100) == 9 and round(p[0] * 100) == 67 and round(p[1] * 100) == 24
# ratio cat/dog = e
assert round(e[0] / e[1], 2) == 2.72
out = io.StringIO()
with contextlib.redirect_stdout(out):
    exec(open('code/part-17-softmax.py').read())
assert out.getvalue() == "[0.67 0.24 0.09] 1.0\ncat\n[0.67 0.24 0.09]\n", out.getvalue()
assert len(open('code/part-17-softmax.py').read().strip().split('\n')) == 10
print("all checks pass")
