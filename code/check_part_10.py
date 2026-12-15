# Asserts every number spoken in script/part-10-decision-tree.txt.
import numpy as np
X = np.array([[1,1],[1.5,2.5],[2,1.5],[2.5,3.5],[3,4.5],[4,1.5],[4.5,3.5],[5,2.5]])
y = np.array([0,1,0,0,0,1,1,1])
def gini(y):
    p = np.bincount(y) / len(y)
    return 1 - (p ** 2).sum()
assert len(X) == 8 and (y == 0).sum() == 4 and (y == 1).sum() == 4
assert gini(y) == 0.5 and gini(y[:1]) == 0.0
assert np.bincount(y).tolist() == [4, 4] and (np.bincount(y) / 8).tolist() == [0.5, 0.5]
assert len(np.unique(X[:, 0])) == 8 and len(np.unique(X[:, 1])) == 5   # 13 candidate cuts
def score(f, t):
    m = X[:, f] <= t
    return (m.sum() * gini(y[m]) + (~m).sum() * gini(y[~m])) / len(y), m
g, m = score(0, 3)
assert m.sum() == 5 and (~m).sum() == 3
assert m.tolist() == [True]*5 + [False]*3
assert round(gini(y[m]), 2) == 0.32 and gini(y[~m]) == 0 and round(g, 2) == 0.2
assert np.bincount(y[m]).tolist() == [4, 1]
g4, m4 = score(0, 4)
assert m4.sum() == 6 and round(gini(y[m4]), 2) == 0.44 and round(g4, 2) == 0.33
g25, m25 = score(0, 2.5)
assert round(g25, 3) == 0.375
allg = sorted((round(score(f, t)[0], 4), f, t) for f in range(2) for t in np.unique(X[:, f]))
assert allg[0][1:] == (0, 3.0) and allg[1][0] == 0.3333
best = (1, 0, 0)
for f in range(2):
    for t in np.unique(X[:, f]):
        m = X[:, f] <= t
        gg = (m.sum() * gini(y[m]) + (~m).sum() * gini(y[~m])) / len(y)
        best = min(best, (gg, f, t))
assert str(np.round(best, 2)) == '[0.2 0.  3. ]', str(np.round(best, 2))
assert len(open('code/part-10-decision-tree.py').read().strip().split('\n')) == 13
print("all checks pass")
