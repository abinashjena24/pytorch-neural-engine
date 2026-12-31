import math

def bce_with_logits(y_true,logits):
    n = len(y_true)
    total_loss = 0
    
    for y,z in zip(y_true,logits):
        L = (max(z,0)-z*y+math.log1p(math.exp(-abs(z))))
        
        total_loss +=L
    return total_loss/n


y_true = [1, 0, 1]

logits = [2.0, -2.0, 1.0]

ext_logits = [100, -100, 38]

print("Normal BCE:", bce_with_logits(y_true, logits))
print("Extreme BCE:", bce_with_logits(y_true, ext_logits))

# Confident but incorrect predictions
wrong_labels = [0, 1, 0]

print("Wrong predictions BCE:",
      bce_with_logits(wrong_labels, ext_logits))