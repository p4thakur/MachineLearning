# Asserts every number spoken in script/part-11-naive-bayes.txt.
import numpy as np
X = np.array([[1,1,0,0],[1,0,0,0],[1,1,0,1],[0,0,1,1],[0,0,1,0],[0,1,1,1]])
y = np.array([1,1,1,0,0,0])
spam, ham = X[y == 1], X[y == 0]
assert X.shape == (6, 4) and len(spam) == 3 and len(ham) == 3
assert spam.sum(axis=0).tolist() == [3, 2, 0, 1] and spam.sum() == 6
assert ham.sum(axis=0).tolist() == [0, 1, 3, 2] and ham.sum() == 6
ps = (spam.sum(axis=0) + 1) / (spam.sum() + 4)
ph = (ham.sum(axis=0) + 1) / (ham.sum() + 4)
assert (spam.sum(axis=0) + 1).tolist() == [4, 3, 1, 2] and (ham.sum(axis=0) + 1).tolist() == [1, 2, 4, 3]
assert np.allclose(ps, [.4, .3, .1, .2]) and np.allclose(ph, [.1, .2, .4, .3])
new = [0, 3]
assert np.isclose(.5 * ps[new].prod(), .04) and np.isclose(.5 * ph[new].prod(), .015)
s = np.log(0.5) + np.log(ps[new]).sum()
h = np.log(0.5) + np.log(ph[new]).sum()
assert round(s, 2) == -3.22 and round(h, 2) == -4.2 and round(h - s, 2) == -0.98
assert round(float(np.exp(h - s)), 3) == 0.375
assert str(np.round(1 / (1 + np.exp(h - s)), 2)) == '0.73'
assert round(np.log(.5), 2) == -0.69
assert len(open('code/part-11-naive-bayes.py').read().strip().split('\n')) == 10
print("all checks pass")
