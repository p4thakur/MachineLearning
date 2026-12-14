import numpy as np
X = np.array([[1,1],[1.6,2],[2.2,1.2],[1.2,2.6],[4.4,4.4],[5,3.8],[3.9,5],[5.2,5.2]])
k = 2
c = np.array([[0.8, 4.6], [5.2, 0.8]])
for step in range(4):
    diff = X[:, None] - c
    d = np.sqrt((diff ** 2).sum(axis=2))
    a = d.argmin(axis=1)
    c = np.array([X[a == j].mean(axis=0) for j in range(k)])
print(a, c.round(2))
