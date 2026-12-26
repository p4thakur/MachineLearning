import numpy as np
tokens = list("low_lower")
for step in range(2):
    pairs = [a + " " + b for a, b in zip(tokens, tokens[1:])]
    names, counts = np.unique(pairs, return_counts=True)
    best = names[counts.argmax()]
    a, b = best.split()
    out, i = [], 0
    while i < len(tokens):
        if i < len(tokens) - 1 and tokens[i] == a and tokens[i + 1] == b:
            out.append(a + b); i += 2
        else:
            out.append(tokens[i]); i += 1
    tokens = out
print(len(tokens), tokens)
