import torch
import torch.nn as nn

torch.manual_seed(42)

X = torch.randn(256, 100)
y = torch.randn(256, 10)

def build_model(init_type):
    
    model=nn.Sequential(
        nn.Linear(100, 64),
        nn.ReLU(),
        nn.Linear(64, 10)
    )

    for layer in model.modules():
        if isinstance(layer,nn.Linear):
            if init_type == "Zero":
                nn.init.zeros_(layer.weight)
            elif init_type == "xavier":
                nn.init.xavier_normal_(layer.weight)

            elif init_type == "kaiming":
                nn.init.kaiming_normal_(
                    layer.weight,
                    nonlinearity="relu"
                )

            nn.init.zeros_(layer.bias)
    return model

for init_type in ["zero", "xavier", "kaiming"]:
    
    model = build_model(init_type)
    optimizer = torch.optim.SGD(model.parameters(),lr =0.01)    
    criterion = nn.MSELoss()
    
    print(f"\n{init_type.upper()} INITIALIZATION")
    for epoch in range(101):
        optimizer.zero_grad()
        
        output = model(X)
        loss = criterion(output,y)
        
        loss.backward()
        
        optimizer.step()
        if epoch % 20 == 0 :
            print(f"Epoch {epoch}: Loss = {loss.item():.6f}")