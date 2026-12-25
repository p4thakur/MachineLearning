# Asserts every number spoken in script/part-20-embeddings.txt.
import numpy as np, io, contextlib
E = np.array([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]])
d = lambda i, j: np.linalg.norm(E[i] - E[j])
assert abs(d(0, 1) - 2 ** .5) < 1e-9 and round(d(0, 1), 2) == 1.41 and d(0, 2) == 2.0
diff = E[0] - E[1]; assert diff.tolist() == [1., -1.]
E[0] -= 0.1 * diff; E[1] += 0.1 * diff
assert np.allclose(E[0], [0.9, 0.1]) and np.allclose(E[1], [0.1, 0.9])
assert round(d(0, 1), 2) == 1.13  # 1.41 * 0.8
E = np.array([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]])
for step in range(30):
    for i, j in [(0, 1), (2, 3)]:
        df = E[i] - E[j]; E[i] -= 0.1 * df; E[j] += 0.1 * df
assert np.allclose(E, [[.5, .5], [.5, .5], [-.5, -.5], [-.5, -.5]], atol=2e-3)
assert round(d(0, 1), 2) == 0.0 and round(d(0, 2), 2) == 1.41
out = io.StringIO()
with contextlib.redirect_stdout(out):
    exec(open('code/part-20-embeddings.py').read())
assert out.getvalue() == "1.41 2.0\n0.0 1.41\n", out.getvalue()
assert len(open('code/part-20-embeddings.py').read().strip().split('\n')) == 11
print("all checks pass")
