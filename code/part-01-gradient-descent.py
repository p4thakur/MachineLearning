import numpy as np
x = np.array([1, 2, 3, 4])
y = np.array([3, 5, 7, 9])
w, b = 0.0, 0.0
lr = 0.05
for step in range(1000):
    p = w * x + b                 # prediction
    err = p - y                   # error
    dw = 2 * np.mean(err * x)     # gradient for w
    db = 2 * np.mean(err)         # gradient for b
    w -= lr * dw; b -= lr * db    # step downhill
print(round(w, 2), round(b, 2))
