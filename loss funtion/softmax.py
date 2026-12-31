import math

#def softmax(logits):
 #  total = sum(exp_val)
  #  probabilities = [x/total for x in exp_val]
    
   # return probabilities

def stable_softmax(logits):
    max_val = max(logits)
    
    exp_vals = [math.exp(x-max_val) for x in logits]
    
    total = sum(exp_vals)
    
    return [x/total for x in exp_vals]

if __name__ == '__main__':
    logits = [2.0, 1.0, 0.1]

    probs = stable_softmax(logits)

    print("Probabilities:", probs)
    print("Sum:", sum(probs))
    print("Predicted class:", probs.index(max(probs)))

    ext_logits = [1000, 1001, 1002]
    ext_probs = stable_softmax(ext_logits)

    print("extreme probabilities:",ext_probs)

    comb_logits=[2, 1, 0.1, 1000, 1001, 1002]
    comb_prob=stable_softmax(comb_logits)
    print("proba:",comb_prob)
