import numpy as np
X = np.array([[1,1,0,0],[1,0,0,0],[1,1,0,1],[0,0,1,1],[0,0,1,0],[0,1,1,1]])
y = np.array([1,1,1,0,0,0])
spam, ham = X[y == 1], X[y == 0]
ps = (spam.sum(axis=0) + 1) / (spam.sum() + 4)
ph = (ham.sum(axis=0) + 1) / (ham.sum() + 4)
new = [0, 3]
s = np.log(0.5) + np.log(ps[new]).sum()
h = np.log(0.5) + np.log(ph[new]).sum()
print(np.round(1 / (1 + np.exp(h - s)), 2))
