import numpy as np
E = np.array([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]])
pairs = [(0, 1), (2, 3)]  # cat+dog, king+queen
dist = lambda i, j: np.linalg.norm(E[i] - E[j])
print(round(dist(0, 1), 2), round(dist(0, 2), 2))
for step in range(30):
    for i, j in pairs:
        diff = E[i] - E[j]
        E[i] -= 0.1 * diff
        E[j] += 0.1 * diff
print(round(dist(0, 1), 2), round(dist(0, 2), 2))
