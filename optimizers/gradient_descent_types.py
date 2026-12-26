X = [1.0, 2.0, 3.0, 4.0]
Y = [3.0, 5.0, 7.0, 9.0]

# Model: y = wx + b

def predict(x, w, b):
    return w * x + b


def calculate_gradients(X,Y,w,b):
    n = len(X)
    
    dw=0
    db=0
    for x,y in zip(X,Y):
        pred = predict(x,w,b)
        error = pred -y
        
        dw += 2*error*x
        db +=2*error
    return dw/n,db/n

def batch_gradient(X,Y,w,b,lr):
    dw,db=calculate_gradients(X,Y,w,b)
    
    w -=lr*dw
    b-=lr*db
    
    return w,b

# Batch Gradient Descent
w, b = 0.0, 0.0

for epoch in range(1000):
    w, b = batch_gradient(X, Y, w, b, 0.01)

print("Batch GD:", w, b)

#stochastic gradient descent

def stochastic_gradient_descent(X,Y,lr,epochs):
    w,b=0.0,0.0
    
    for epoch in range(epochs):
        for x,y in zip(X,Y):
            pred = w * x + b
            error = pred - y
            
            dw = 2 * error * x
            db = 2 * error

            w -= lr * dw
            b -= lr * db
            
    return w,b
    
w, b = stochastic_gradient_descent(
    X, Y,
    lr=0.01,
    epochs=1000
)

print("SGD:", w, b)


#Mini batch gradient descent

def mini_batch( X, Y, lr, epochs, batch_size):
    w, b = 0.0, 0.0
    n = len(X)
    
    for epoch in range(epochs):
        for start in range(0,n,batch_size):
            batch_X=X[start:start+batch_size]
            batch_Y=Y[start:start+batch_size]
            dw =0
            db=0
            for x,y in zip(X,Y):
                pred = w * x + b
                error = pred - y

                dw += 2 * error * x
                db += 2 * error
                
            dw /=len(batch_X)
            db /=len(batch_X)
            
            w-=lr*dw
            b-=lr*db
    return w,b              

w, b = mini_batch(
    X, Y,
    lr=0.01,
    epochs=1000,
    batch_size=2
)

print("Mini-batch GD:", w, b)
