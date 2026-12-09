# Asserts every number spoken in script/part-04-overfitting.txt.
import numpy as np
x = np.arange(8)
y = np.array([2.0, 1.5, 6.0, 5.5, 10.5, 9.0, 14.5, 15.5])
assert list(x) == [0, 1, 2, 3, 4, 5, 6, 7] and len(y) == 8
tr, te = [0, 1, 3, 4, 6, 7], [2, 5]
assert len(tr) == 6 and len(te) == 2 and list(x[te]) == [2, 5]
res = {}
for deg in (1, 5):
    c = np.polyfit(x[tr], y[tr], deg)
    p = np.polyval(c, x)
    seen = np.mean((p[tr] - y[tr]) ** 2)
    new = np.mean((p[te] - y[te]) ** 2)
    res[deg] = (c, p, seen, new)
c1, p1, s1, n1 = res[1]; c5, p5, s5, n5 = res[5]
assert list(c1.round(2)) == [2.19, 0.57]
assert s1.round(2) == 1.41 and n1.round(2) == 3.77
assert len(c5) == 6 and s5.round(2) == 0.0 and abs(s5) < 1e-9
assert y[2] == 6 and p5[2].round(1) == 1.9
assert y[5] == 9 and p5[5].round(1) == 13.9
assert n5.round(2) == 20.53 and n5 > 5 * n1
print("all checks pass")
