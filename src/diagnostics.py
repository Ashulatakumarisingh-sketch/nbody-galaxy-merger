import numpy as np
from numba import njit

@njit
def compute_total_energy(pos, vel, mass, G=1.0, softening=0.1):
    """
    Computes Total Kinetic Energy (KE) and Gravitational Potential Energy (PE).
    Total Energy E = KE + PE should remain constant.
    """
    N = pos.shape[0]
    ke = 0.5 * np.sum(mass * np.sum(vel**2, axis=1))
    
    pe = 0.0
    eps2 = softening ** 2
    for i in range(N):
        for j in range(i + 1, N):
            dx = pos[j, 0] - pos[i, 0]
            dy = pos[j, 1] - pos[i, 1]
            dz = pos[j, 2] - pos[i, 2]
            dist = np.sqrt(dx*dx + dy*dy + dz*dz + eps2)
            pe -= G * mass[i] * mass[j] / dist

    return ke, pe, ke + pe
