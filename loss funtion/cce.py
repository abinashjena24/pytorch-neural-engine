import math

def categorical_cross_entropy(y_true,probabilities):
    epsilon = 1e-7
    n = len(y_true)
    
    total_loss = 0
    
    for actual,probs in zip(y_true,probabilities):
        correct_proba = max(epsilon,probs[actual])
        
        total_loss += -math.log(correct_proba)
        
    return total_loss/n

######################################################
##############  STABLE CCE USING LSE #################
######################################################

def stable_cce(logits,target):
    max_val = max(logits)
    log_sum_exp = max_val + math.log(sum(math.exp(z-max_val) for z in logits))
    
    return log_sum_exp - logits[target]

def batch_cce(logits_batch, targets):
    losses = [
        stable_cce(logits, target)
        for logits, target in zip(logits_batch, targets)
    ]

    return sum(losses) / len(losses)


if __name__ == '__main__':
    y_true = [0, 1, 2]

    probabilities = [
    [0.659, 0.242, 0.099],
    [0.1, 0.8, 0.1],
    [0.1, 0.2, 0.7]
    ]

    print("CCE:", categorical_cross_entropy(y_true, probabilities))
    logits = [2.0, 1.0, 0.1]
    target = 0

    print("Stable CCE:", stable_cce(logits, target))

    # Extreme test
    extreme_logits = [1000, 1001, 1002]

    print(
    "Extreme CCE:",
    stable_cce(extreme_logits, 2)
    )
    logits_batch = [
    [2.0, 1.0, 0.1],
    [1000.0, 1001.0, 1002.0],
    [1.0, 3.0, 2.0]
    ]

    targets = [0, 2, 1]
    print("Batch CCE:", batch_cce(logits_batch, targets))
