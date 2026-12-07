def train(xs, ys, lr=0.05, steps=1000):
    w, b = 0.0, 0.0                        # start
    n = len(xs)
    for step in range(steps):
        dw, db = 0.0, 0.0
        for x, y in zip(xs, ys):
            err = (w * x + b) - y          # miss
            dw += 2 * err * x / n          # slope for w
            db += 2 * err / n              # slope for b
        w -= lr * dw                       # step downhill
        b -= lr * db
    return w, b

w, b = train([1, 2, 3, 4], [3, 5, 7, 9])  # -> 2.0, 1.0


if __name__ == "__main__":
    # Checks behind every number in the script.
    def loss(w, b, xs, ys):
        return sum(((w * x + b) - y) ** 2 for x, y in zip(xs, ys)) / len(xs)

    xs, ys = [1, 2, 3, 4], [3, 5, 7, 9]
    assert loss(0, 0, xs, ys) == 41
    w1, b1 = train(xs, ys, steps=1)
    assert (round(w1, 4), round(b1, 4)) == (1.75, 0.6)
    assert round(loss(w1, b1, xs, ys), 2) == 1.13
    w2, b2 = train(xs, ys, steps=2)
    assert round(loss(w2, b2, xs, ys), 2) == 0.04
    assert (round(w, 3), round(b, 3)) == (2.0, 1.0)
    assert round(w * 5 + b, 3) == 11.0
    wb, bb = train(xs, ys, lr=0.2, steps=1)
    assert (round(wb, 4), round(loss(wb, bb, xs, ys))) == (7.0, 224)
    print("all checks pass")
