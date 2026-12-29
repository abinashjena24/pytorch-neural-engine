import torch
from day06_mlp.models import MLP


def test_output_shape():
    model = MLP(
        input_dim=10,
        hidden_dims=[32, 16],
        output_dim=3
    )

    x = torch.randn(5, 10)
    output = model(x)

    assert output.shape == (5, 3)


def test_parameter_count():
    model = MLP(
        input_dim=10,
        hidden_dims=[32, 16],
        output_dim=3
    )

    total_params = sum(p.numel() for p in model.parameters())

    assert total_params == 931
def test_parameter_registration():
    model = MLP(
        input_dim=10,
        hidden_dims=[32, 16],
        output_dim=3
    )

    linear_layers = [
        module for module in model.modules()
        if isinstance(module, torch.nn.Linear)
    ]

    registered_params = list(model.parameters())

    assert len(linear_layers) == 3
    assert len(registered_params) == 6

    print("Linear layers:", len(linear_layers))
    print("Registered parameters:", len(registered_params))

def test_gradient_propagation():
    model = MLP(
        input_dim=10,
        hidden_dims=[32, 16],
        output_dim=3
    )

    x = torch.randn(5, 10)
    target = torch.randn(5, 3)

    output = model(x)
    loss = torch.nn.functional.mse_loss(output, target)

    loss.backward()

    for name, param in model.named_parameters():
        assert param.grad is not None, f"{name} has no gradient"
        assert torch.isfinite(param.grad).all(), f"{name} has invalid gradient"

    print("Loss:", loss.item())
    print("All parameters received finite gradients.")
    
def test_deterministic_initialization():
    torch.manual_seed(42)

    model1 = MLP(
        input_dim=10,
        hidden_dims=[32, 16],
        output_dim=3
    )

    torch.manual_seed(42)

    model2 = MLP(
        input_dim=10,
        hidden_dims=[32, 16],
        output_dim=3
    )

    for p1, p2 in zip(model1.parameters(), model2.parameters()):
        assert torch.equal(p1, p2)

    print("Both models have identical initial parameters.")
    
def test_invalid_config():
    invalid_configs = [
        {"input_dim": 0, "hidden_dims": [32], "output_dim": 3},
        {"input_dim": 10, "hidden_dims": [-5], "output_dim": 3},
        {"input_dim": 10, "hidden_dims": [32], "output_dim": 0},
        {"input_dim": 10, "hidden_dims": [32], "output_dim": 3, "activation": "unknown"},
        {"input_dim": 10, "hidden_dims": [32], "output_dim": 3, "init": "unknown"},
    ]

    for config in invalid_configs:
        try:
            MLP(**config)
        except (ValueError, Exception):
            continue
        else:
            raise AssertionError(f"Invalid config was accepted: {config}")

    print("All invalid configurations were rejected.")
    
def test_empty_hidden_dims():
    model = MLP(
        input_dim=10,
        hidden_dims=[],
        output_dim=3
    )

    x = torch.randn(5, 10)
    output = model(x)

    linear_layers = [
        module for module in model.modules()
        if isinstance(module, torch.nn.Linear)
    ]

    assert output.shape == (5, 3)
    assert len(linear_layers) == 1

    print("Empty hidden dimensions supported.")
    print("Linear layers:", len(linear_layers))
    
def test_overfit_one_batch():
    torch.manual_seed(42)

    model = MLP(
        input_dim=10,
        hidden_dims=[32, 16],
        output_dim=3
    )

    x = torch.randn(16, 10)
    target = torch.randn(16, 3)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = torch.nn.MSELoss()

    initial_loss = loss_fn(model(x), target).item()

    for step in range(300):
        optimizer.zero_grad()

        output = model(x)
        loss = loss_fn(output, target)

        loss.backward()
        optimizer.step()

    final_loss = loss_fn(model(x), target).item()

    print("Initial loss:", initial_loss)
    print("Final loss:", final_loss)

    assert final_loss < 0.05
    assert final_loss < initial_loss

    print("Model successfully overfit one batch.")

if __name__ == "__main__":
    test_output_shape()
    test_parameter_count()
    test_parameter_registration()
    test_gradient_propagation()
    test_deterministic_initialization()
    test_invalid_config()
    test_empty_hidden_dims()
    test_overfit_one_batch()

    print("All tests passed!")