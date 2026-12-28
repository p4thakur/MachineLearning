import numpy as np
words = ["low", "_", "low", "e", "r"]
E = np.array([[2, 0], [0, 1], [2, 0], [1, 2], [1, 1]])
q = E[4]
X = E[:4]
s = X @ q
e = np.exp(s)
w = e / e.sum()
out = w @ X
print(w.round(2), out.round(2))
