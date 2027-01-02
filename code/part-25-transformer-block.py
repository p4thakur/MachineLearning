import numpy as np
E = np.array([[2, 0], [0, 1], [2, 0], [1, 2], [1, 1]])
Wk = np.array([[0, 1], [1, 0]])
Wv = np.array([[1, 0], [0, 2]])
W1 = np.array([[1, -1], [-1, 1]])
W2 = np.array([[1, 0], [0, 2]])
x = E[4]
s = x @ (E[:4] @ Wk).T
e = np.exp(s)
w = e / e.sum()
a = w @ (E[:4] @ Wv)
x = x + a
h = np.maximum(0, x @ W1)
x = x + h @ W2
print(x.round(2))
