import math

def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def binary_cross_entropy(y_true, proba):
    epsilon = 1e-7
    n = len(y_true)
    
    total_loss = 0
    for y, p in zip(y_true, proba):
        p = max(epsilon,min(1-epsilon,p))
        loss = -(y * math.log(p) + (1 - y) * math.log(1 - p))

        total_loss += loss
    return total_loss/n

y_true = [1, 0, 1]
logits = [2.0, -2.0, 1.0]
ext_logits=[100,-100,38]

probabilities = [sigmoid(x) for x in logits]

probabilities_ext = [sigmoid(x) for x in ext_logits]

print("Probabilities:", probabilities)
print("BCE:", binary_cross_entropy(y_true, probabilities))

print("extreme Probabilities:", probabilities_ext)
print("BCE(ext):", binary_cross_entropy(y_true, probabilities_ext))
