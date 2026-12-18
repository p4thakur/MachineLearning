import numpy as np
z = np.array([-1, 3, -2, 1, -3, 5])
def relu(s):
    return np.maximum(0, s)
def sigmoid(s):
    return 1 / (1 + np.exp(-s))
flat = 3 * (2 * z)
bent = 3 * relu(2 * z)
print(relu(z), sigmoid(z).round(2))
print(flat, bent)
