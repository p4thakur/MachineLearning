# Asserts every number spoken in script/part-02-learning-rate.txt.
import numpy as np

x = np.array([1, 2, 3, 4])
y = np.array([3, 5, 7, 9])
loss = lambda w, b: np.mean((w * x + b - y) ** 2)


def run(lr, steps):
    w, b = 0.0, 0.0
    for _ in range(steps):
        err = w * x + b - y
        dw, db = 2 * np.mean(err * x), 2 * np.mean(err)
        w -= lr * dw; b -= lr * db
    return w, b


assert loss(0, 0) == 41
w, b = run(0.001, 1)
assert round(w, 3) == 0.035 and round(loss(w, b), 1) == 39.6
w, b = run(0.001, 20)
assert f"{loss(w, b):.3g}" == "20.9"
w, b = run(0.05, 1)
assert round(w, 2) == 1.75 and round(loss(w, b), 1) == 1.1
w, b = run(0.05, 20)
assert f"{loss(w, b):.3g}" == "0.0075"
w, b = run(0.2, 1)
assert round(w, 6) == 7 and round(loss(w, b)) == 224
w, b = run(0.2, 2)
assert round(w, 6) == -9.4 and round(loss(w, b)) == 1229
w, b = run(0.2, 20)
assert f"{loss(w, b):.3g}" == "2.41e+16"
print("all checks pass")
