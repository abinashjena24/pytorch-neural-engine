import torch
import torch.nn as nn
from mse import mse_gradient, mse_loss

# Test 1: Normal predictions
y_true = [10, 20, 30]
y_pred = [8, 18, 25]

print("Manual MSE:", mse_loss(y_true, y_pred))
print("Manual Gradient:", mse_gradient(y_true, y_pred))


# Test 2: Identical predictions
i_y_true = [10, 20, 30]
i_y_pred = [10, 20, 30]

print("\nIdentical predictions:")
print("MSE:", mse_loss(i_y_true, i_y_pred))


# Test 3: PyTorch MSE and gradients
y_true_t = torch.tensor([10.0, 20.0, 30.0])
y_pred_t = torch.tensor([8.0, 18.0, 25.0], requires_grad=True)

loss_fn = nn.MSELoss()
loss = loss_fn(y_pred_t, y_true_t)

loss.backward()

print("\nPyTorch Results:")
print("MSE:", loss.item())
print("Gradient:", y_pred_t.grad.tolist())

# Test 4: Compare gradients
manual_grad = mse_gradient(y_true, y_pred)

torch_grad = y_pred_t.grad.tolist()

assert abs(mse_loss(y_true,y_pred)- loss.item()) < 1e-6

for m,t in zip(manual_grad,torch_grad):
    assert abs(m-t)< 1e-6
    
print("\n All test passed")