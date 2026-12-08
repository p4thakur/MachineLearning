# Asserts every number spoken in script/part-03-many-features.txt.
import numpy as np

X = np.array([[1, 0, 2], [0, 1, 1], [2, 1, 0], [1, 2, 1]])
y = np.array([8, 2, 3, 3])
assert X.shape == (4, 3) and list(X[0]) == [1, 0, 2] and len(y) == 4
w = np.zeros(3)
err = X @ w - y
assert list(err) == [-8, -2, -3, -3] and np.mean(err ** 2) == 21.5
grad = 2 * X.T @ err / len(y)
assert list(grad) == [-8.5, -5.5, -10.5]
ws = []
for step in range(100):
    err = X @ w - y
    w -= 0.1 * (2 * X.T @ err / len(y))
    ws.append(w.copy())
    if step == 0:
        assert list(w.round(2)) == [0.85, 0.55, 1.05]
        assert round(np.mean((X @ w - y) ** 2), 1) == 6.6
assert ws[0][1] < ws[1][1] < ws[1][1] + 1 and ws[1][1] > 0 and ws[-1][1] < 0   # rises, then sinks below zero
assert max(v[1] for v in ws) > ws[0][1]
assert list(w.round(2)) == [2, -1, 3]
assert np.mean((X @ w - y) ** 2).round(2) == 0
assert 1 * 2 + 2 * 3 == 8
print("all checks pass")
