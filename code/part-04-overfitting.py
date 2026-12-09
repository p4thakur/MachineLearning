import numpy as np
x = np.arange(8)
y = np.array([2.0, 1.5, 6.0, 5.5, 10.5, 9.0, 14.5, 15.5])
tr, te = [0, 1, 3, 4, 6, 7], [2, 5]
for deg in (1, 5):
    c = np.polyfit(x[tr], y[tr], deg)
    p = np.polyval(c, x)
    seen = np.mean((p[tr] - y[tr]) ** 2)
    new = np.mean((p[te] - y[te]) ** 2)
    print(deg, seen.round(2), new.round(2))
