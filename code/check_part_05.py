# Asserts every number spoken in script/part-05-regularization.txt.
import numpy as np
x = np.arange(8)
y = np.array([2.0, 1.5, 6.0, 5.5, 10.5, 9.0, 14.5, 15.5])
tr, te = [0, 1, 3, 4, 6, 7], [2, 5]
F = np.vander(x / 7, 6)
assert F.shape == (8, 6) and list(F[:, -1]) == [1.0] * 8
R = {}
for lam in (0, 0.1, 1, 10):
    M = F[tr].T @ F[tr] + lam * np.eye(6)
    w = np.linalg.solve(M, F[tr].T @ y[tr])
    p = F @ w
    seen = np.mean((p[tr] - y[tr]) ** 2); new = np.mean((p[te] - y[te]) ** 2)
    R[lam] = (w, p, seen, new)
    print(lam, np.abs(w).max().round(1), seen.round(2), new.round(2))
w0, p0, s0, n0 = R[0]
assert np.abs(w0).max().round(1) == 983.7 and s0.round(2) == 0.0 and n0.round(2) == 20.53
w1, p1, s1, n1 = R[0.1]
assert np.abs(w1).max().round(1) == 7.8 and s1.round(2) == 1.53 and n1.round(2) == 2.68
w2, p2, s2, n2 = R[1]
assert np.abs(w2).max().round(1) == 4.0 and s2.round(2) == 4.26 and n2.round(2) == 1.18
assert p2[2].round(1) == 4.5 and p2[5].round(1) == 9.0
w3, p3, s3, n3 = R[10]
assert np.abs(w3).max().round(1) == 2.2 and s3.round(2) == 25.1 and n3.round(2) == 12.35
assert n2 < n1 < n0 and n2 < n3 and s0 < s1 < s2 < s3
assert n0 / n2 > 17
print("all checks pass")
