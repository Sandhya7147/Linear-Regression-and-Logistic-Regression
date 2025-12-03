import numpy as np    

def compute_cost(X,y,w,b):    
    z = X @ w + b
    f_wb = 1/(1+np.exp(-z))
    m = X.shape[0]
    
    loss = (-y) * (np.log(f_wb)) - (1 - y) * (np.log(1-f_wb))
    loss_sum = loss.sum()
    cost = (1/(m)) * loss_sum
    return cost

def compute_gradient(X, y, w, b): 
    
    m,n = X.shape
    z = X @ w + b
    f_wb = 1/(1+np.exp(-z))
    err = f_wb - y
    c1 = err[:, None] * X      
    dj_dw = (1/m) * (c1.sum(axis=0))
    dj_db = (1/m) * (err.sum())
    return dj_dw,dj_db
    

def gradient_descent(X, y, w, b, iters, alpha):
    J_history = []
    
    w = np.array(w, dtype=np.float64)
    b = float(b)
    initial_j = compute_cost(X, y, w, b) 
    J_history.append(initial_j)
    for i in range(iters):
        dj_dw,dj_db = compute_gradient(X,y,w,b)
        w = w - alpha*dj_dw
        b = b - alpha*dj_db
        j = compute_cost(X,y,w,b)
        J_history.append(j)
    return w,b,J_history
 
