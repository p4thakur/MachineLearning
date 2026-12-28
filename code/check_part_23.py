# Asserts every number spoken in script/part-23-attention.txt.
import numpy as np, io, contextlib
E = np.array([[2,0],[0,1],[2,0],[1,2],[1,1]]); assert len(E) == 5
q = E[4]; X = E[:4]; assert q.tolist() == [1,1] and X.shape == (4,2)
s = X @ q; assert s.tolist() == [2,1,2,3]
e = np.exp(s); assert e.round(1).tolist() == [7.4,2.7,7.4,20.1] and round(e.sum(),1) == 37.6
w = e / e.sum(); assert w.round(2).tolist() == [0.2,0.07,0.2,0.53] and abs(w.sum()-1) < 1e-9
out = w @ X; assert out.round(2).tolist() == [1.32,1.14]
buf = io.StringIO()
with contextlib.redirect_stdout(buf): exec(open('code/part-23-attention.py').read())
assert buf.getvalue() == "[0.2  0.07 0.2  0.53] [1.32 1.14]\n", buf.getvalue()
n = len(open('code/part-23-attention.py').read().strip().split('\n')); assert n == 10, n
print("all checks pass")
