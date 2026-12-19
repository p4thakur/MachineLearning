import numpy as np
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
W1 = np.array([[1, 1], [1, 1]])
b1 = np.array([0, -1])
W2 = np.array([1, -2])
s = X @ W1 + b1
h = np.maximum(0, s)
y = h @ W2
print(h.tolist())
print(y)
