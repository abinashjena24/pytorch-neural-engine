
from pydantic import ValidationError
from day06_mlp.models.config import MLPConfig

# Test 1: Valid configuration
config = MLPConfig(
    input_dim=10,
    hidden_dims=[32, 16],
    output_dim=3
)
print("Valid config:", config)

# Test 2: Empty hidden dimensions
linear_config = MLPConfig(
    input_dim=10,
    hidden_dims=[],
    output_dim=3
)
print("Linear config:", linear_config)

# Test 3: Invalid input dimension
try:
    MLPConfig(
        input_dim=0,
        hidden_dims=[32],
        output_dim=3
    )
except ValidationError:
    print("Invalid dimension correctly rejected")

# Test 4: Invalid activation
try:
    MLPConfig(
        input_dim=10,
        hidden_dims=[32],
        output_dim=3,
        activation="unknown",  # type: ignore[arg-type]
    )
except ValidationError:
    print("Invalid activation correctly rejected")
