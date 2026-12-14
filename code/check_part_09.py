# Asserts every number spoken in script/part-09-k-means.txt.
import numpy as np
X = np.array([[1,1],[1.6,2],[2.2,1.2],[1.2,2.6],[4.4,4.4],[5,3.8],[3.9,5],[5.2,5.2]])
k = 2
c = np.array([[0.8, 4.6], [5.2, 0.8]])
hist = []
for step in range(4):
    diff = X[:, None] - c
    d = np.sqrt((diff ** 2).sum(axis=2))
    a = d.argmin(axis=1)
    hist.append((d.copy(), a.copy()))
    c = np.array([X[a == j].mean(axis=0) for j in range(k)])
    hist[-1] += (c.copy(),)
assert len(X) == 8 and d.shape == (8, 2)
d0, a0, c0 = hist[0]
assert d0[0].round(2).tolist() == [3.61, 4.2] and a0[0] == 0
assert a0.tolist() == [0, 0, 1, 0, 0, 1, 0, 1]
assert (a0 == 0).sum() == 5 and (a0 == 1).sum() == 3
assert c0.round(2).tolist() == [[2.42, 3.0], [4.13, 3.4]]
d1, a1, c1 = hist[1]
assert a1.tolist() == [0, 0, 0, 0, 1, 1, 1, 1]
assert c1.round(2).tolist() == [[1.5, 1.7], [4.62, 4.6]]
for s in (2, 3):
    assert hist[s][1].tolist() == a1.tolist() and np.allclose(hist[s][2], c1)
assert a.tolist() == [0, 0, 0, 0, 1, 1, 1, 1]
assert len(open('code/part-09-k-means.py').read().strip().split('\n')) == 10
print("all checks pass")
