import numpy as np
X = np.array([[1,1],[5,5],[1,2],[4,5],[1,3],[6,5]])
y = np.array([-1,1,-1,1,-1,1])
w, b = np.zeros(2), 0
for epoch in range(2):
    for x, t in zip(X, y):
        if t * (x @ w + b) <= 0:
            w = w + t * x
            b = b + t
print(w, b, np.sign(X @ w + b))
