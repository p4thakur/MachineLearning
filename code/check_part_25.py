# Asserts every number spoken in script/part-25-transformer-block.txt.
import numpy as np, io, contextlib
E = np.array([[2,0],[0,1],[2,0],[1,2],[1,1]]); assert E.shape == (5,2)
Wk = np.array([[0,1],[1,0]]); Wv = np.array([[1,0],[0,2]])
W1 = np.array([[1,-1],[-1,1]]); W2 = np.array([[1,0],[0,2]])
x = E[4]; assert x.tolist() == [1,1]
s = x @ (E[:4] @ Wk).T; assert s.tolist() == [2,1,2,3]
e = np.exp(s); w = e / e.sum(); assert w.round(2).tolist() == [0.2,0.07,0.2,0.53]
a = w @ (E[:4] @ Wv); assert a.round(2).tolist() == [1.32,2.28]
x1 = x + a; assert x1.round(2).tolist() == [2.32,3.28]
z = x1 @ W1; assert z.round(2).tolist() == [-0.96,0.96]
h = np.maximum(0, z); assert h.round(2).tolist() == [0,0.96]
m = h @ W2; assert m.round(2).tolist() == [0,1.92]
x2 = x1 + m; assert x2.round(2).tolist() == [2.32,5.21]
buf = io.StringIO()
with contextlib.redirect_stdout(buf): exec(open('code/part-25-transformer-block.py').read())
assert buf.getvalue() == "[2.32 5.21]\n", buf.getvalue()
n = len(open('code/part-25-transformer-block.py').read().strip().split('\n')); assert n == 15, n
print("all checks pass")
