import math
import torch

def my_relu(x):
    return torch.where(x > 0, x, torch.zeros_like(x))


def my_relu_gradient(x):
    return (x > 0).float()

def my_sigmoid(x):
    return 1 / (1 + torch.exp(-x))


def my_sigmoid_gradient(x):
    s = my_sigmoid(x)
    return s * (1 - s)

def my_tanh(x):
    exp = torch.exp(x)
    exp_neg = torch.exp(-x)
    
    return (exp - exp_neg) / (exp + exp_neg)

def my_tanh_gradient(x):
    t = my_tanh(x)
    return 1 - t ** 2
    
    
def my_gelu(x):
    return 0.5 * x * (
        1 + torch.erf(x / math.sqrt(2))
    )


def my_gelu_gradient(x):
    phi = 0.5 * (
        1 + torch.erf(x / math.sqrt(2))
    )

    pdf = (
        torch.exp(-0.5 * x**2)
        / math.sqrt(2 * math.pi)
    )

    return phi + x * pdf