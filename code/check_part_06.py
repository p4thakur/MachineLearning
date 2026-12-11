# Asserts every number spoken in script/part-06-logistic-regression.txt.
import numpy as np
X = np.array([[1, 2], [2, 1], [2, 3], [4, 4], [5, 3], [5, 5]])
y = np.array([0, 0, 0, 1, 1, 1])
assert X.shape == (6, 2)
w, b = np.zeros(2), 0.0
H = []
for step in range(200):
    p = 1 / (1 + np.exp(-(X @ w + b)))
    err = p - y
    if step == 0:
        assert (p == 0.5).all() and list(err) == [.5, .5, .5, -.5, -.5, -.5]
        g = X.T @ err
        assert list(g) == [-4.5, -3.0] and list(g / 6) == [-.75, -.5]
        assert err.mean() == 0
    w -= 0.5 * X.T @ err / 6
    b -= 0.5 * err.mean()
    if step == 0:
        assert list(w) == [0.375, 0.25] and b == 0
assert list(w.round(2)) == [2.05, -0.08] and round(b, 2) == -5.78
assert list(p.round(2)) == [0.02, 0.15, 0.13, 0.89, 0.99, 0.98]
assert abs(w[1]) < 0.1 and 1 / (1 + np.exp(0)) == 0.5
print("all checks pass")
