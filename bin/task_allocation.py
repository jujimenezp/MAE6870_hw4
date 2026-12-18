import numpy as np
import random
import pandas as pd
import matplotlib.pyplot as plt

class task_system:
    """Defines all the objects needed to allocate tasks. Robots, patches, demands, costs, etc"""
    def __init__(self, N=24, #Number of robots
                 demands=[6,6,4,4], #Demands of each patch
                 boundary_lower = [0,0], #Lower domain boundaries
                 boundary_upper = [1,1], #Upper domain boundaries
                 rng_seed = 3386077822130284517, #Random number generator seed
                 ):
        self.N = N
        self.demands = np.array(demands)
        self.N_patches = len(demands)
        self.bnd_lower = boundary_lower
        self.bnd_upper = boundary_upper 
        self.rng = np.random.default_rng(seed=rng_seed)

        # Patches positions. Currently, corners of domain
        self.patches_pos = np.array([[self.bnd_lower[0],self.bnd_upper[0],self.bnd_upper[0],self.bnd_lower[0]],
                           [self.bnd_lower[1],self.bnd_lower[1],self.bnd_upper[1],self.bnd_upper[1]]])
        # Robots depots. Uniformly distributed across domain
        self.depots = self.rng.random((2,self.N))
        self.depots[0] = self.depots[0]*(self.bnd_upper[0]-self.bnd_lower[0]) - self.bnd_lower[0]
        self.depots[1] = self.depots[1]*(self.bnd_upper[1]-self.bnd_lower[1]) - self.bnd_lower[1]
        self.a = np.zeros(self.N, dtype=int) # Robots assignments
        self.n = np.zeros(self.N_patches, dtype=int) # Number of robots at each patch
        self.c = pd.DataFrame(np.zeros((self.N,self.N_patches))) # Costs
        self.y = np.zeros(self.N_patches) # Resources collected

    def set_true_cost(self):
        c = np.zeros((self.N,self.N_patches))
        for i in range(self.N):
            for j in range(self.N_patches):
                c[i,j] = 0.2 + 2*np.linalg.norm(self.depots[:,i] - self.patches_pos[:,j])
        self.c = pd.DataFrame(c)
        self.c_true = self.c.copy()
        return self.c

    def set_noise_cost(self,sigma,min_c=0.05,Z=None):
        c = self.set_true_cost()
        if Z is None:
            Z = self.rng.normal(size=c.shape)
        self.c = np.maximum(min_c,c + sigma*Z)
        return self.c

    def set_resources_collected(self):
        y = np.minimum(self.n,self.demands)
        self.y = y
        return y


def market_bidding_round(s :task_system, current_demands, unassigned_robots :set):
    c = s.c.iloc[list(unassigned_robots),np.nonzero(current_demands > 0)[0]]
    i,j = c.stack().idxmin() # Returns the first unassigned robot with minimum cost

    unassigned_robots.remove(i)
    assert current_demands[j] != 0
    current_demands[j] -= 1
    s.n[j] += 1
    assert s.a[i] == 0
    s.a[i] = j+1
    return i,j+1

def market_service_interval(s: task_system):
    current_demands = s.demands.copy()
    unassisgned_robots = set(np.arange(s.N))
    s.n = np.zeros(s.N_patches)
    s.a = np.zeros(s.N)
    allocations = []
    resources_collected = []

    while any(current_demands):
        i,j = market_bidding_round(s,current_demands,unassisgned_robots)
        y = s.set_resources_collected()
        allocations.append([i,j,s.c_true.iloc[i,j-1]])
        resources_collected.append(y)

    return np.array(allocations), np.array(resources_collected), s.a

def threshold_service_interval(s :task_system):
    threshold = 0.5
    rho = 0.2
    w0 = 0.05
    theta = threshold * s.c

    robots = [i for i in range(s.N)]
    s.rng.shuffle(robots)
    for i in robots:
        if s.rng.random() < rho:
            j = s.a[i]
            if j != 0:
                s.n[j-1] -= 1
            s.a[i] = 0
            si = np.maximum(s.demands-s.n, 0)
            wi = si**2 / (si**2 + theta.iloc[i]**2)
            Z = w0 + np.sum(wi)
            probs = [w0 / Z]
            probs = np.append(probs, wi / Z)
            j_new = s.rng.choice([i for i in range(s.N_patches+1)], p=probs)
            s.a[i] = j_new
            if j_new != 0:
                s.n[j_new-1] += 1
    resources_collected = s.set_resources_collected()
    allocations = [[i, s.a[i], s.c_true.iloc[i,s.a[i]-1]]  for i in robots if s.a[i] > 0]
    return np.array(allocations), np.array(resources_collected), s.a
            