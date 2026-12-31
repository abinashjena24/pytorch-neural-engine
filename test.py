import torch
x = torch.randn(5,5)
print(x)

print(x[1])

print(x[:,4])

indices=torch.tensor([0,1,2])

print(x[indices])

rows = torch.narrow(x,dim=0,start=3,length=2)
result = torch.narrow(rows,dim=1,start=3,length=2)
print("res",result)

#val = x > 1

print(x[x>1])

x[0]=0
print(x)

indicess=torch.tensor([0,2,4])
print(x[indicess])

z=x.clone()
z[0]=torch.tensor([1,2,3,4,5])
print(z)

print("Original:", x)
print("Clone:", z)

print("Same memory:", x.data_ptr()==z.data_ptr())