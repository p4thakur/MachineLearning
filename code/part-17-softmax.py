import numpy as np
names = ["cat", "dog", "bird"]
z = np.array([2., 1., 0.])
e = np.exp(z)
p = e / e.sum()
print(np.round(p, 2), p.sum())
print(names[p.argmax()])
big = np.array([1002., 1001., 1000.])
e2 = np.exp(big - big.max())
print(np.round(e2 / e2.sum(), 2))
