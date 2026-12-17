import numpy as np

def F(y,demands):
    K = y.shape[0]
    F = np.sum(y) / (K*np.sum(demands))
    return F

def E(allocations,y):
    K = allocations.shape[0]
    c = allocations[:,:,2]
    E = np.sum(allocations[:,:,2]) / (np.sum(y))
    return E

def B(a):
    N = a.shape[1]
    K = a.shape[0]
    W = np.zeros(N)
    for i in range(N):
        for k in range(K):
            if a[k,i] > 0:
                W[i] += 1
    W_avg = np.sum(W) / N
    B = np.sqrt(1/N * np.sum((W-W_avg)**2)) / W_avg
    return B