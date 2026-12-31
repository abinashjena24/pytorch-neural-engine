
from softmax import stable_softmax

def softmax_cce_gradient(logits,target):
    probabilities = stable_softmax(logits)
    targets = [1 if i == target else 0
              for i in range(len(logits))]
    gradients = [p-y for p,y in zip(probabilities,targets)]
    
    return gradients

logits = [2.0, 1.0, 0.1]
target = 0

print("Gradient:", softmax_cce_gradient(logits, target))