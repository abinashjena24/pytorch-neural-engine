
import torch
from softmax import stable_softmax

test_logits = torch.tensor([2.0, 1.0, 0.1])

manual_probs = stable_softmax(test_logits.tolist())
torch_probs = torch.softmax(test_logits, dim=0)

print("Manual:", manual_probs)
print("PyTorch:", torch_probs.tolist())

assert all(
    abs(m - t) < 1e-6
    for m, t in zip(manual_probs, torch_probs.tolist())
)

assert abs(sum(manual_probs) - 1.0) < 1e-6

assert all(0 <= p <= 1 for p in manual_probs)

print("All Softmax tests passed!")
