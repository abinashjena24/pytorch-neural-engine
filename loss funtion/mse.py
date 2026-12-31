def mse_loss(y_true,y_pred):
    n=len(y_true)
    
    mse = 0
    for actual,pred in zip(y_true,y_pred):
        mse+=(actual-pred)**2
    
    return mse/n




#gradient

def mse_gradient(y_true,y_pred):
    n=len(y_true)
    
    gradients = []
    
    for actual,pred in zip(y_true,y_pred):
        gg = (2/n)*(pred-actual)
        gradients.append(gg)
    
    return gradients
        
