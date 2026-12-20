import numpy as np
x = np.array([0, 1])
W1 = np.array([[1., 1.], [1., 1.]])
b1 = np.array([0., -1.])
W2 = np.array([3., -2.])
s = x @ W1 + b1
h = np.maximum(0, s)
y = h @ W2
dy = y - 1
dh = dy * W2
ds = dh * (s > 0)
W1 -= 0.05 * np.outer(x, ds)
b1 -= 0.05 * ds
W2 -= 0.05 * dy * h
print(y)
print(np.round(np.maximum(0, x @ W1 + b1) @ W2, 2))
