# Asserts every number spoken in script/part-12-perceptron.txt.
import numpy as np
X = np.array([[1,1],[5,5],[1,2],[4,5],[1,3],[6,5]])
y = np.array([-1,1,-1,1,-1,1])
assert X.shape == (6, 2) and (y == -1).sum() == 3 and (y == 1).sum() == 3
w, b = np.zeros(2), 0
log = []
for epoch in range(2):
    mistakes = 0
    for i, (x, t) in enumerate(zip(X, y)):
        s = x @ w + b
        if t * s <= 0:
            w = w + t * x; b = b + t; mistakes += 1
            log.append((epoch, i, float(s), w.tolist(), int(b)))
    if epoch == 1: assert mistakes == 0
assert log == [(0, 0, 0.0, [-1, -1], -1), (0, 1, -11.0, [4, 4], 0), (0, 2, 12.0, [3, 2], -1), (0, 4, 8.0, [2, -1], -2)], log
assert len(log) == 4
# fourth point (4,5) with w=(3,2), b=-1 scores 21 and is right; sixth (6,5) with w=(2,-1), b=-2 scores 5
assert 4*3 + 5*2 - 1 == 21 and 6*2 - 5 - 2 == 5
assert w.tolist() == [2, -1] and b == -2
assert np.sign(X @ w + b).tolist() == [-1, 1, -1, 1, -1, 1]
assert (X @ w + b).tolist() == [-1, 3, -2, 1, -3, 5]
assert str((w, b, np.sign(X @ w + b)))
assert len(open('code/part-12-perceptron.py').read().strip().split('\n')) == 10
print("all checks pass")
