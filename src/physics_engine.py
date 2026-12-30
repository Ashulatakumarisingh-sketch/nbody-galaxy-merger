import numpy as np
from numba import njit, prange

@njit(parallel=True)
def compute_accelerations(pos, mass, core_indices, halo_mass, halo_scale_radius, G=1.0, softening=0.15):
    """
    Computes gravitational acceleration from:
    1. All visible star particles + central SMBHs (with Plummer softening)
    2. Moving Hernquist Dark Matter Halos centered on each galaxy core
    """
    N = pos.shape[0]
    acc = np.zeros((N, 3), dtype=np.float64)
    eps2 = softening ** 2

    for i in prange(N):
        ax, ay, az = 0.0, 0.0, 0.0
        xi, yi, zi = pos[i, 0], pos[i, 1], pos[i, 2]
        
        # 1. N-Body Star-Star & Star-Core Gravity
        for j in range(N):
            if i != j:
                dx = pos[j, 0] - xi
                dy = pos[j, 1] - yi
                dz = pos[j, 2] - zi
                dist_sq = dx*dx + dy*dy + dz*dz + eps2
                inv_dist3 = 1.0 / (dist_sq * np.sqrt(dist_sq))
                f = G * mass[j] * inv_dist3
                ax += f * dx
                ay += f * dy
                az += f * dz

        # 2. Hernquist Dark Matter Halo Potential: a_DM = -G * M_halo / (r + a)^2 * r_hat
        for k in range(len(core_indices)):
            c_idx = core_indices[k]
            if i != c_idx:  # Halo moves with its central core
                dx = pos[c_idx, 0] - xi
                dy = pos[c_idx, 1] - yi
                dz = pos[c_idx, 2] - zi
                r = np.sqrt(dx*dx + dy*dy + dz*dz + eps2)
                a_scale = halo_scale_radius[k]
                f_halo = G * halo_mass[k] / (r * (r + a_scale)**2)
                ax += f_halo * dx
                ay += f_halo * dy
                az += f_halo * dz

        acc[i, 0] = ax
        acc[i, 1] = ay
        acc[i, 2] = az
    return acc

def leapfrog_step(pos, vel, acc, mass, core_indices, halo_mass, halo_scale_radius, dt, G=1.0, softening=0.15):
    vel_half = vel + 0.5 * acc * dt
    pos_new = pos + vel_half * dt
    acc_new = compute_accelerations(pos_new, mass, core_indices, halo_mass, halo_scale_radius, G, softening)
    vel_new = vel_half + 0.5 * acc_new * dt
    return pos_new, vel_new, acc_new
