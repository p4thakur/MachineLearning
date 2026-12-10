import numpy as np
x = np.arange(8)
y = np.array([2.0, 1.5, 6.0, 5.5, 10.5, 9.0, 14.5, 15.5])
tr, te = [0, 1, 3, 4, 6, 7], [2, 5]
F = np.vander(x / 7, 6)
for lam in (0, 0.1, 1, 10):
    M = F[tr].T @ F[tr] + lam * np.eye(6)
    w = np.linalg.solve(M, F[tr].T @ y[tr])
    p = F @ w
    seen = np.mean((p[tr] - y[tr]) ** 2)
    new = np.mean((p[te] - y[te]) ** 2)
    print(lam, np.abs(w).max().round(1), seen.round(2), new.round(2))
