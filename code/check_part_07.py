# Asserts every number spoken in script/part-07-cross-entropy.txt.
import numpy as np
X = np.array([[1, 2], [2, 1], [2, 3], [4, 4], [5, 3], [5, 5]])
y = np.array([0, 0, 0, 1, 1, 1])
w, b = np.zeros(2), 0.0
for step in range(200):
    p = 1 / (1 + np.exp(-(X @ w + b)))
    loss = -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()
    if step == 0:
        first = loss
        assert (p == 0.5).all() and round(float(-np.log(.5)), 2) == 0.69 and round(first, 2) == 0.69
    err = p - y
    w -= 0.5 * X.T @ err / 6
    b -= 0.5 * err.mean()
assert round(loss, 2) == 0.08
c = -np.log([0.9, 0.5, 0.01]).round(2)
assert list(c) == [0.11, 0.69, 4.61]
assert round((1 - 0.01) ** 2, 2) == 0.98            # squared error for the same mistake, never above 1
assert 4.61 / 0.98 > 4.5                             # "almost five times more"
# slope of the loss with respect to the score is p - y (finite difference)
for z, yy in [(0.7, 1), (-1.3, 0), (2.0, 1)]:
    f = lambda z: -(yy * np.log(1 / (1 + np.exp(-z))) + (1 - yy) * np.log(1 - 1 / (1 + np.exp(-z))))
    assert abs((f(z + 1e-6) - f(z - 1e-6)) / 2e-6 - (1 / (1 + np.exp(-z)) - yy)) < 1e-6
# program is 12 lines
assert len(open('code/part-07-cross-entropy.py').read().strip().split('\n')) == 12
print("all checks pass")
