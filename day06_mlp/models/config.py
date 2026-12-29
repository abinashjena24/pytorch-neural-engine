from typing import Literal

from pydantic import BaseModel, Field, field_validator



class MLPConfig(BaseModel):

    input_dim: int = Field(gt=0)
    hidden_dims: list[int]
    output_dim: int = Field(gt=0)

    activation: Literal["relu", "gelu", "tanh", "sigmoid"] = "relu"

    init: Literal["kaiming", "xavier", "default"] = "kaiming"

    @field_validator("hidden_dims")
    @classmethod
    def validate_hidden_dims(cls, dims):
        if any(dim <= 0 for dim in dims):
            raise ValueError("hidden dimensions must be positive")
        return dims
