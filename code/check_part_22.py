# Asserts every number spoken in script/part-22-bigram-model.txt.
import numpy as np, io, contextlib
vocab = ["low", "_", "e", "r"]
text = "low _ low e r _ low _ low _ low e r".split()
assert len(text) == 13 and len(vocab) == 4
ids = np.array([vocab.index(w) for w in text]); assert ids.tolist() == [0,1,0,2,3,1,0,1,0,1,0,2,3]
assert len(list(zip(ids, ids[1:]))) == 12
C = np.zeros((4, 4), dtype=int)
for a, b in zip(ids, ids[1:]): C[a, b] += 1
assert C[0].tolist() == [0, 3, 2, 0] and C[0].sum() == 5
assert C[1].tolist() == [4, 0, 0, 0] and C[2].tolist() == [0, 0, 0, 2] and C[3].tolist() == [0, 1, 0, 0]
P = C / C.sum(axis=1, keepdims=True)
assert P[0].tolist() == [0, 0.6, 0.4, 0] and P.sum(axis=1).tolist() == [1, 1, 1, 1]
rng = np.random.default_rng(2); t = 0; out = [vocab[t]]
for _ in range(5):
    t = rng.choice(4, p=P[t]); out.append(vocab[t])
assert out == ["low", "_", "low", "e", "r", "_"] and len(out) == 6
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    exec(open('code/part-22-bigram-model.py').read())
assert buf.getvalue() == "low _ low e r _\n", buf.getvalue()
n = len(open('code/part-22-bigram-model.py').read().strip().split('\n')); assert n == 15, n
print("all checks pass")
