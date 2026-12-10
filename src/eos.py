import numpy as np
M_SUN_KM = 1.476625 #mass scale in km
class PolytropeEOS:
    def __init__(self, K: float, gamma: float):
        self.K = K
        self.gamma = gamma
    def pressure(self, eps: float) :
        if eps <= 0.0:
            return 0.0
        return self.K * (eps ** self.gamma)
    def energy_density(self, pressure: float) :
        if pressure <= 0.0:
            return 0.0
        return (pressure / self.K) ** (1.0 / self.gamma)