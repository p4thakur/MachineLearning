import numpy as np
X = np.arange(8.) / 4
y = 2 * X + 1
for bs in (8, 2):
    rng = np.random.default_rng(0)
    w, b = 0., 0.
    for epoch in range(5):
        order = rng.permutation(8)
        for i in range(0, 8, bs):
            k = order[i:i + bs]
            err = w * X[k] + b - y[k]
            w -= 0.1 * (err * X[k]).mean()
            b -= 0.1 * err.mean()
    print(bs, np.round(((w * X + b - y) ** 2).mean(), 2))
