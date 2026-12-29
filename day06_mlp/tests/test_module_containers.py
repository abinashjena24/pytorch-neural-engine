import torch
import torch.nn as nn

# Sequential
seq = nn.Sequential(
    nn.Linear(10, 32),
    nn.ReLU(),
    nn.Linear(32, 3)
)

# ModuleList
modules = nn.ModuleList([
    nn.Linear(10, 32),
    nn.ReLU(),
    nn.Linear(32, 3)
])

# Ordinary Python list
ordinary = [
    nn.Linear(10, 32),
    nn.ReLU(),
    nn.Linear(32, 3)
]

print("Sequential parameters:",
      len(list(seq.parameters())))

print("ModuleList parameters:",
      len(list(modules.parameters())))

# Ordinary list has no registered parameters
class BadModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = ordinary

bad = BadModel()

print("Python list parameters:",
      len(list(bad.parameters())))