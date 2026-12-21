import numpy as np
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
t = np.array([0., 1., 1., 0.])
W1 = np.ones((2, 2))
b1 = np.array([0., -1.])
W2 = np.array([3., -2.])
for _ in range(100):
    s = X @ W1 + b1
    h = np.maximum(0, s)
    y = h @ W2
    dy = y - t
    ds = np.outer(dy, W2) * (s > 0)
    W1 -= 0.02 * X.T @ ds
    b1 -= 0.02 * ds.sum(axis=0)
    W2 -= 0.02 * h.T @ dy
print(np.round(y, 2))
