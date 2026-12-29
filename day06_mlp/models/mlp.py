import torch.nn as nn
from typing import Literal
from .config import MLPConfig

ACTIVATIONS = {
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "tanh": nn.Tanh,
    "sigmoid": nn.Sigmoid
}


class MLP(nn.Module):
    def __init__(self,
                 input_dim: int,
                 hidden_dims: list[int],
                 output_dim:int,
                 activation: Literal["relu", "gelu", "tanh", "sigmoid"] = "relu",
                init: Literal["kaiming", "xavier", "default"] = "kaiming") :
        super().__init__()
        
        config = MLPConfig(
            input_dim=input_dim,
            hidden_dims=hidden_dims,
            output_dim=output_dim,
            activation=activation,
            init=init,
        )
        
        #use validated values 
        input_dim = config.input_dim
        hidden_dims = config.hidden_dims
        output_dim = config.output_dim
        activation = config.activation
        init = config.init
        
        dims = [input_dim,*hidden_dims,output_dim]
        layers=[]
        
        for i in range(len(dims) - 1):

            layers.append(
                nn.Linear(dims[i], dims[i + 1])
            )

            # No activation after output layer
            if i < len(dims) - 2:
                layers.append(ACTIVATIONS[activation]())
                
        self.net=nn.Sequential(*layers)
        self._init_weights(init)
        
    def _init_weights(self,init):
        for m in self.modules():
            if isinstance(m,nn.Linear):
                if init == "kaiming":
                    nn.init.kaiming_normal_(
                        m.weight,
                        nonlinearity="relu"
                    )

                elif init == "xavier":
                    nn.init.xavier_normal_(m.weight)

                elif init != "default":
                    raise ValueError(f"unknown init: {init}")

                nn.init.zeros_(m.bias)
    def forward(self,x):
        return self.net(x)