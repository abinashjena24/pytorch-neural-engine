import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Active Device: {device}\n")
tens1=torch.randn(1000,1000)
tens2=torch.randn(1000,1000)
print(tens1.device)
tens1=tens1.to(device)
tens2=tens2.to(device)

print(tens1.device,tens2.device)

result_gpu = torch.matmul(tens1, tens2)
print("GPU matmul result:", result_gpu.shape, "on", result_gpu.device)

result_cpu=result_gpu.cpu()
print("Back on CPU:      ", result_cpu.device, "\n")

cpu_tensor=torch.randn(3,3)
gpu_tensor=torch.randn(3,3,device=device)

try:
    bad_op = cpu_tensor+gpu_tensor
except RuntimeError as e:
    print("Device mismatch raised RuntimeError:")
    print(" ", e)