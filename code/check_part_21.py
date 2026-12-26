# Asserts every number spoken in script/part-21-tokenization.txt.
import numpy as np, io, contextlib
t = list("low_lower"); assert len(t) == 9
pairs = [a + " " + b for a, b in zip(t, t[1:])]; assert len(pairs) == 8
names, counts = np.unique(pairs, return_counts=True)
assert dict(zip(names, counts)) == {"l o": 2, "o w": 2, "w _": 1, "_ l": 1, "w e": 1, "e r": 1}
assert names[counts.argmax()] == "l o" and counts.max() == 2
def merge(t, a, b):
    out, i = [], 0
    while i < len(t):
        if i < len(t) - 1 and t[i] == a and t[i + 1] == b: out.append(a + b); i += 2
        else: out.append(t[i]); i += 1
    return out
t = merge(t, "l", "o"); assert t == ["lo", "w", "_", "lo", "w", "e", "r"] and len(t) == 7
pairs = [a + " " + b for a, b in zip(t, t[1:])]; assert len(pairs) == 6
names, counts = np.unique(pairs, return_counts=True)
assert dict(zip(names, counts)) == {"lo w": 2, "w _": 1, "_ lo": 1, "w e": 1, "e r": 1}
assert names[counts.argmax()] == "lo w"
t = merge(t, "lo", "w"); assert t == ["low", "_", "low", "e", "r"] and len(t) == 5
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    exec(open('code/part-21-tokenization.py').read())
assert buf.getvalue() == "5 ['low', '_', 'low', 'e', 'r']\n", buf.getvalue()
n = len(open('code/part-21-tokenization.py').read().strip().split('\n')); assert n == 15, n
print("all checks pass")
