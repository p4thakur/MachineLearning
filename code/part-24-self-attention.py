import numpy as np
E = np.array([[2, 0], [0, 1], [2, 0], [1, 2], [1, 1]])
Wq = np.array([[1, 0], [0, 1]])
Wk = np.array([[0, 1], [1, 0]])
Wv = np.array([[1, 0], [0, 2]])
Q, K, V = E @ Wq, E @ Wk, E @ Wv
s = Q[4] @ K[:4].T
e = np.exp(s)
w = e / e.sum()
out = w @ V[:4]
print(w.round(2), out.round(2))
