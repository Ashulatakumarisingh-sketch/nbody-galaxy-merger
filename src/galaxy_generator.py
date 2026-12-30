import numpy as np

def create_disk_galaxy(n_stars, center_pos, center_vel, central_mass=200.0, 
                       halo_mass=1200.0, halo_scale_radius=3.5, disk_radius=4.5, G=1.0, tilt_angle=0.0):
    """
    Generates a disk galaxy embedded in a Hernquist Dark Matter Halo.
    Produces a realistic flat Galactic Rotation Curve.
    """
    pos = np.zeros((n_stars + 1, 3))
    vel = np.zeros((n_stars + 1, 3))
    mass = np.ones(n_stars + 1) * (15.0 / n_stars)
    mass[0] = central_mass

    r = np.random.uniform(0.5, disk_radius, n_stars)
    theta = np.random.uniform(0, 2 * np.pi, n_stars)

    x = r * np.cos(theta)
    y = r * np.sin(theta)
    z = np.random.normal(0, 0.08, n_stars)

    # Enclosed mass at radius r = M_central + M_halo * (r^2 / (r + a)^2)
    m_halo_enclosed = halo_mass * (r**2) / ((r + halo_scale_radius)**2)
    v_circ = np.sqrt(G * (central_mass + m_halo_enclosed) / r)

    vx = -v_circ * np.sin(theta)
    vy = v_circ * np.cos(theta)
    vz = np.zeros(n_stars)

    cos_a, sin_a = np.cos(tilt_angle), np.sin(tilt_angle)
    y_rot = y * cos_a - z * sin_a
    z_rot = y * sin_a + z * cos_a
    vy_rot = vy * cos_a - vz * sin_a
    vz_rot = vy * sin_a + vz * cos_a

    pos[1:, 0], pos[1:, 1], pos[1:, 2] = x, y_rot, z_rot
    vel[1:, 0], vel[1:, 1], vel[1:, 2] = vx, vy_rot, vz_rot

    pos += np.array(center_pos)
    vel += np.array(center_vel)

    return pos, vel, mass, r, v_circ
