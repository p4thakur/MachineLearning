# Asserts every number spoken in script/part-16-training-xor.txt.
import numpy as np, io, contextlib
X = np.array([[0,0],[0,1],[1,0],[1,1]]); t = np.array([0.,1.,1.,0.])
W1 = np.ones((2,2)); b1 = np.array([0.,-1.]); W2 = np.array([3.,-2.])
def fwd():
    s = X @ W1 + b1; h = np.maximum(0, s); return s, h, h @ W2
s, h, y = fwd(); dy = y - t
assert y.tolist() == [0,3,3,4] and dy.tolist() == [0,2,2,4] and (dy**2).mean() == 6
assert (s > 0).tolist() == [[False,False],[True,False],[True,False],[True,True]]
ds = np.outer(dy, W2) * (s > 0)
assert ds[:,0].tolist() == [0,6,6,12] and ds[:,1].tolist() == [0,0,0,-8]
gW1 = X.T @ ds; gb1 = ds.sum(axis=0); gW2 = h.T @ dy
assert gW1.tolist() == [[18,-8],[18,-8]] and gb1.tolist() == [24,-8] and gW2.tolist() == [12,4]
W1 = W1 - .02*gW1; b1 = b1 - .02*gb1; W2 = W2 - .02*gW2
assert np.allclose(W1, [[.64,1.16],[.64,1.16]]) and np.allclose(W2, [2.76,-2.08])
loss = {}
for i in range(1, 101):
    s, h, y = fwd(); dy = y - t; loss[i] = (dy**2).mean()
    ds = np.outer(dy, W2) * (s > 0)
    W1 -= .02*X.T@ds; b1 -= .02*ds.sum(axis=0); W2 -= .02*h.T@dy
assert round(loss[1], 2) == 0.94      # loss after one step
# loss[k] is the loss after k steps (the first step was done by hand above)
assert round(loss[10], 2) == 0.04     # after ten steps
assert loss[50] < 0.01                # after fifty steps
assert np.round(y, 2).tolist() == [0,1,1,0]
out = io.StringIO()
with contextlib.redirect_stdout(out):
    exec(open('code/part-16-training-xor.py').read())
assert out.getvalue() == "[0. 1. 1. 0.]\n", out.getvalue()
assert len(open('code/part-16-training-xor.py').read().strip().split('\n')) == 16
print("all checks pass")
