
import random
import matplotlib.pyplot as plt


# Dataset: y = 2x + 1
X = [1.0, 2.0, 3.0, 4.0]
Y = [3.0, 5.0, 7.0, 9.0]


def calculate_loss(w, b):
    predictions = [w * x + b for x in X]
    return sum((p - y) ** 2 for p, y in zip(predictions, Y)) / len(X)


def calculate_gradients(w, b, indices):
    n = len(indices)

    dw = 0
    db = 0

    for i in indices:
        prediction = w * X[i] + b
        error = prediction - Y[i]

        dw += 2 * error * X[i]
        db += 2 * error

    return dw / n, db / n


def train(optimizer, epochs=500):
    w, b = 0.0, 0.0

    # Optimizer settings
    lr = 0.01
    beta1 = 0.9
    beta2 = 0.999
    eps = 1e-8
    weight_decay = 0.01

    # Optimizer states
    velocity_w = velocity_b = 0.0
    square_w = square_b = 0.0

    m_w = m_b = 0.0
    v_w = v_b = 0.0

    losses = []

    for epoch in range(1, epochs + 1):

        if optimizer == "SGD":
            indices = list(range(len(X)))
            random.shuffle(indices)

            for i in indices:
                dw, db = calculate_gradients(w, b, [i])
                w -= lr * dw
                b -= lr * db

        elif optimizer == "Mini-batch GD":
            indices = list(range(len(X)))
            random.shuffle(indices)

            for start in range(0, len(X), 2):
                batch = indices[start:start + 2]
                dw, db = calculate_gradients(w, b, batch)

                w -= lr * dw
                b -= lr * db

        else:
            dw, db = calculate_gradients(w, b, range(len(X)))

            if optimizer == "GD":
                w -= lr * dw
                b -= lr * db

            elif optimizer == "Momentum":
                velocity_w = beta1 * velocity_w + dw
                velocity_b = beta1 * velocity_b + db

                w -= lr * velocity_w
                b -= lr * velocity_b

            elif optimizer == "RMSprop":
                square_w = beta1 * square_w + (1 - beta1) * dw**2
                square_b = beta1 * square_b + (1 - beta1) * db**2

                w -= lr * dw / (square_w**0.5 + eps)
                b -= lr * db / (square_b**0.5 + eps)

            elif optimizer in ("Adam", "AdamW"):
                m_w = beta1 * m_w + (1 - beta1) * dw
                m_b = beta1 * m_b + (1 - beta1) * db

                v_w = beta2 * v_w + (1 - beta2) * dw**2
                v_b = beta2 * v_b + (1 - beta2) * db**2

                m_w_hat = m_w / (1 - beta1**epoch)
                m_b_hat = m_b / (1 - beta1**epoch)

                v_w_hat = v_w / (1 - beta2**epoch)
                v_b_hat = v_b / (1 - beta2**epoch)

                update_w = m_w_hat / (v_w_hat**0.5 + eps)
                update_b = m_b_hat / (v_b_hat**0.5 + eps)

                if optimizer == "Adam":
                    w -= lr * update_w
                    b -= lr * update_b

                else:
                    w -= lr * (update_w + weight_decay * w)
                    b -= lr * (update_b + weight_decay * b)

        losses.append(calculate_loss(w, b))

    return w, b, losses


# Run all optimizers
optimizers = [
    "GD",
    "SGD",
    "Mini-batch GD",
    "Momentum",
    "RMSprop",
    "Adam",
    "AdamW"
]

results = {}

for name in optimizers:
    random.seed(42)

    w, b, losses = train(name)

    results[name] = (w, b, losses)

    print(f"\n{name}")
    print(f"Weight: {w:.6f}")
    print(f"Bias:   {b:.6f}")
    print(f"Loss:   {losses[-1]:.10f}")


# Plot training loss
plt.figure(figsize=(11, 6))

for name, (w, b, losses) in results.items():
    plt.plot(losses, label=name)

plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.title("Optimizer Comparison")
plt.yscale("log")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("optimizer_comparison.png")
plt.show()
