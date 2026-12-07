# Asserts every number spoken in script/part-01-gradient-descent.txt.
import numpy as np

x = np.array([1, 2, 3, 4])
y = np.array([3, 5, 7, 9])
loss = lambda w, b: np.mean((w * x + b - y) ** 2)


def run(steps, lr=0.05):
    w, b = 0.0, 0.0
    for _ in range(steps):
        err = w * x + b - y
        dw, db = 2 * np.mean(err * x), 2 * np.mean(err)
        w -= lr * dw; b -= lr * db
    return w, b, dw, db


assert loss(0, 0) == 41
w, b, dw, db = run(1)
assert (dw, db) == (-35, -12) and (round(w, 4), round(b, 4)) == (1.75, 0.6)
assert round(loss(w, b), 1) == 1.1
w, b, *_ = run(2)
assert round(loss(w, b), 2) == 0.04
w, b, *_ = run(1000)
assert (round(w, 2), round(b, 2)) == (2.0, 1.0)
w, b, *_ = run(1, lr=0.2)
assert round(loss(w, b)) == 224            # part two teaser
print("all checks pass")
