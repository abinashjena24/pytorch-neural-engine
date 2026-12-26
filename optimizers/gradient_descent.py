
def loss(w):
    return (w - 5) ** 2

def gradient(w):
    return 2 * (w - 5)

learning_rates = [0.001, 0.1, 0.5, 0.9, 1.0, 1.1]

for lr in learning_rates:
    w = 2.0

    for _ in range(20):
        w -= lr * gradient(w)

    print(
        f"LR: {lr:<5} "
        f"Weight: {w:>12.6f} "
        f"Loss: {loss(w):>12.6f}"
    )
