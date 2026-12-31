import torch

# 1. Determine the active hardware device
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Actice Device: {device}\n")

base_tensor = torch.tensor([[1.0,2.0], [3.0, 4.0]])
print("CPU tensor (default):")
print(base_tensor)
print(f"Location: {base_tensor.device}\n")

# 3. Transfer the tensor to your RTX 4050 memory
gpu_tensor = base_tensor.to(device)
print(gpu_tensor)
print(f"Location: {gpu_tensor.device}\n")

random_weights = torch.randn(3,3,device=device)
print("Random Initialized Weights (3x3 Matrix on GPU):")
print(random_weights)


# --- 5. VIEWS VS COPIES ---
print("--- VIEWS VS COPIES ---")
base_matrix = torch.tensor([[1., 2., 3.], 
                            [4., 5., 6.]])
print(f"Original shape: {base_matrix.shape}")

view_matrix = base_matrix.view(3, 2)
print(f"Viewed shape (3x2):\n{view_matrix}")
view_matrix[0, 0] = 99.0
print(f"Original matrix after modifying the view:\n{base_matrix}\n")

transposed = base_matrix.t()
print(f"Is transposed contiguous? {transposed.is_contiguous()}")

# .view() fails on non-contiguous tensors. .reshape() handles it safely (copying if necessary).

safely_reshaped = transposed.reshape(6)
print(f"Safely reshaped non-contiguous tensor:\n{safely_reshaped}\n")

# --- 7. BROADCASTING WITHOUT LOOPS ---
print("--- BROADCASTING ---")
# PyTorch automatically expands smaller tensors to match larger ones during math
one_matrix = torch.ones(3,3)
add_vector = torch.tensor([10., 20., 30.])

broadcast_result = one_matrix + add_vector
print(f"Matrix + Vector (Broadcasting):\n{broadcast_result}")

