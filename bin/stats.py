import numpy as np

def F(y,demands):
    K = y.shape[0]
    F = np.sum(y) / (K*np.sum(demands))
    return F

def E(allocations,y):
    collected = np.sum(y)
    if collected == 0:
        return np.nan
    effort = sum(np.sum(interval[:, 2]) for interval in allocations if interval.size > 0)
    return effort/collected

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