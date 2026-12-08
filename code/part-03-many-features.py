import numpy as np
X = np.array([[1, 0, 2], [0, 1, 1], [2, 1, 0], [1, 2, 1]])
y = np.array([8, 2, 3, 3])
w = np.zeros(3)
for step in range(100):
    err = X @ w - y
    grad = 2 * X.T @ err / len(y)
    w -= 0.1 * grad
loss = np.mean((X @ w - y) ** 2)
print(w.round(2), loss.round(2))
