import numpy as np
X = np.array([[1,1],[1.5,2.5],[2,1.5],[2.5,3.5],[3,4.5],[4,1.5],[4.5,3.5],[5,2.5]])
y = np.array([0,1,0,0,0,1,1,1])
def gini(y):
    p = np.bincount(y) / len(y)
    return 1 - (p ** 2).sum()
best = (1, 0, 0)
for f in range(2):
    for t in np.unique(X[:, f]):
        m = X[:, f] <= t
        g = (m.sum() * gini(y[m]) + (~m).sum() * gini(y[~m])) / len(y)
        best = min(best, (g, f, t))
print(np.round(best, 2))
