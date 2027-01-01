# Asserts every number spoken in script/part-24-self-attention.txt.
import numpy as np, io, contextlib
E = np.array([[2,0],[0,1],[2,0],[1,2],[1,1]]); assert E.shape == (5,2)
Wq = np.array([[1,0],[0,1]]); Wk = np.array([[0,1],[1,0]]); Wv = np.array([[1,0],[0,2]])
Q, K, V = E @ Wq, E @ Wk, E @ Wv
assert Q.tolist() == E.tolist()
assert K.tolist() == [[0,2],[1,0],[0,2],[2,1],[1,1]]
assert V.tolist() == [[2,0],[0,2],[2,0],[1,4],[1,2]]
assert Q[4].tolist() == [1,1] and K[:4].shape == (4,2)
s = Q[4] @ K[:4].T; assert s.tolist() == [2,1,2,3]
e = np.exp(s); assert e.round(1).tolist() == [7.4,2.7,7.4,20.1] and round(e.sum(),1) == 37.6
w = e / e.sum(); assert w.round(2).tolist() == [0.2,0.07,0.2,0.53]
out = w @ V[:4]; assert out.round(2).tolist() == [1.32,2.28]
# part 23 mixed the raw rows E and got (1.32, 1.14)
assert (w @ E[:4]).round(2).tolist() == [1.32,1.14]
buf = io.StringIO()
with contextlib.redirect_stdout(buf): exec(open('code/part-24-self-attention.py').read())
assert buf.getvalue() == "[0.2  0.07 0.2  0.53] [1.32 2.28]\n", buf.getvalue()
n = len(open('code/part-24-self-attention.py').read().strip().split('\n')); assert n == 11, n
print("all checks pass")
