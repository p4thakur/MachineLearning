import numpy as np
X = np.array([[1, 2], [2, 1], [2, 3], [4, 4], [5, 3], [5, 5]])
y = np.array([0, 0, 0, 1, 1, 1])
w, b = np.zeros(2), 0.0
for step in range(200):
    p = 1 / (1 + np.exp(-(X @ w + b)))
    err = p - y
    w -= 0.5 * X.T @ err / 6
    b -= 0.5 * err.mean()
print(w.round(2), b.round(2), p.round(2))
