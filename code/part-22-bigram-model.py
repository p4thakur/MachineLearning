import numpy as np
vocab = ["low", "_", "e", "r"]
text = "low _ low e r _ low _ low _ low e r".split()
ids = np.array([vocab.index(w) for w in text])
C = np.zeros((4, 4), dtype=int)
for a, b in zip(ids, ids[1:]):
    C[a, b] += 1
P = C / C.sum(axis=1, keepdims=True)
rng = np.random.default_rng(2)
t = 0
out = [vocab[t]]
for _ in range(5):
    t = rng.choice(4, p=P[t])
    out.append(vocab[t])
print(" ".join(out))
