# Asserts every number spoken in script/part-08-k-nearest-neighbors.txt.
import numpy as np
X = np.array([[1, 2], [2, 1], [2, 3], [4, 4], [5, 3], [5, 5]])
y = np.array([0, 0, 0, 1, 1, 1])
q = np.array([3, 3])
k = 3
d = np.sqrt(((X - q) ** 2).sum(axis=1))
near = np.argsort(d)[:k]
votes = np.bincount(y[near])
label = votes.argmax()
assert list(d.round(2)) == [2.24, 2.24, 1.0, 1.41, 2.0, 2.83]
assert list(near) == [2, 3, 4]
assert list(y[near]) == [0, 1, 1]
assert d[near].max() == 2.0                      # circle of radius two catches exactly the three
assert (d <= 2.0).sum() == 3
assert list(votes) == [1, 2] and label == 1
# k = 1: only the closest point votes -> no
assert np.bincount(y[np.argsort(d)[:1]]).argmax() == 0
assert (y == 0).sum() == 3 and (y == 1).sum() == 3 and len(X) == 6
assert len(open('code/part-08-k-nearest-neighbors.py').read().strip().split('\n')) == 10
print("all checks pass")
