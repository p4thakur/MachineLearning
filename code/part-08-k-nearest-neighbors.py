import numpy as np
X = np.array([[1, 2], [2, 1], [2, 3], [4, 4], [5, 3], [5, 5]])
y = np.array([0, 0, 0, 1, 1, 1])
q = np.array([3, 3])
k = 3
d = np.sqrt(((X - q) ** 2).sum(axis=1))
near = np.argsort(d)[:k]
votes = np.bincount(y[near])
label = votes.argmax()
print(d.round(2), near, votes, label)
