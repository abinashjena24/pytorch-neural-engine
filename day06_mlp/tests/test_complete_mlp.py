import torch

from day06_mlp.models import MLP

model = MLP(
    input_dim=10,
    hidden_dims=[32, 16],
    output_dim=3,
    activation="relu",
    init="kaiming"
)

x = torch.randn(5, 10)

output = model(x)

print(model)
print("Output shape:", output.shape)

print("\nParameters:")
for name, param in model.named_parameters():
    print(name, param.shape)