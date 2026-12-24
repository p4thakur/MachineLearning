import numpy as np
for kind, lr in (("plain", 0.09), ("momentum", 0.04), ("adam", 0.8)):
    p, v, s = np.array([10., 1.]), np.zeros(2), np.zeros(2)
    for t in range(1, 21):
        d = np.array([1., 20.]) * p
        if kind == "plain":
            step = d
        elif kind == "momentum":
            v = 0.7 * v + d
            step = v
        else:
            v = 0.7 * v + 0.3 * d
            s = 0.999 * s + 0.001 * d ** 2
            step = v / (1 - 0.7 ** t) / (np.sqrt(s / (1 - 0.999 ** t)) + 1e-8)
        p = p - lr * step
    print(kind, np.round((p ** 2 * [1, 20]).sum() / 2, 2))
