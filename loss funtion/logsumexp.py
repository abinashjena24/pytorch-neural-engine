
import math

def logsumexp(logits):
    max_val = max(logits)

    total = sum(
        math.exp(x - max_val)
        for x in logits
    )

    return max_val + math.log(total)


print("Normal:", logsumexp([2, 1, 0.1]))

print("Extreme:", logsumexp([1000, 1001, 1002]))
