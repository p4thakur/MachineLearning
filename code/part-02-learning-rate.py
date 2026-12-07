import numpy as np
x = np.array([1, 2, 3, 4])
y = np.array([3, 5, 7, 9])
for lr in [0.001, 0.05, 0.2]:
    w, b = 0.0, 0.0
    for step in range(20):
        err = w * x + b - y
        dw = 2 * np.mean(err * x)
        db = 2 * np.mean(err)
        w -= lr * dw; b -= lr * db
    loss = np.mean((w * x + b - y) ** 2)
    print(lr, f"{loss:.3g}")
