import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from src.galaxy_generator import create_disk_galaxy
from src.physics_engine import compute_accelerations, leapfrog_step

def run_simulation():
    os.makedirs("results", exist_ok=True)
    np.random.seed(42)

    G = 1.0
    softening = 0.15
    dt = 0.01
    n_steps = 1200
    save_every = 10

    # Galaxy 1 & 2 with Dark Matter Halos
    M_c1, M_h1, a1 = 150.0, 1000.0, 3.0
    M_c2, M_h2, a2 = 100.0, 700.0, 2.5

    pos1, vel1, mass1, r1, v_circ1 = create_disk_galaxy(
        n_stars=600, center_pos=[-7.5, -2.5, 0.0], center_vel=[2.4, 0.5, 0.0],
        central_mass=M_c1, halo_mass=M_h1, halo_scale_radius=a1, disk_radius=4.5, G=G, tilt_angle=0.4
    )
    pos2, vel2, mass2, _, _ = create_disk_galaxy(
        n_stars=400, center_pos=[7.5, 2.5, 1.0], center_vel=[-2.8, -0.5, -0.2],
        central_mass=M_c2, halo_mass=M_h2, halo_scale_radius=a2, disk_radius=3.5, G=G, tilt_angle=-0.5
    )

    # Save Galactic Rotation Curve Comparison Plot (Huge plus for KAIST!)
    r_sort = np.sort(r1)
    v_keplerian = np.sqrt(G * M_c1 / r_sort)  # Without Dark Matter
    v_total = np.sqrt(G * (M_c1 + M_h1 * (r_sort**2) / ((r_sort + a1)**2)) / r_sort)  # With Dark Matter

    plt.figure(figsize=(7, 4.5))
    plt.plot(r_sort, v_total, label='With Hernquist Dark Matter Halo (Observed)', color='#d62728', lw=2)
    plt.plot(r_sort, v_keplerian, '--', label='Baryonic Matter Only (Keplerian Decline)', color='#1f77b4', lw=1.8)
    plt.xlabel('Galactocentric Radius r (N-body units)')
    plt.ylabel('Circular Orbital Velocity v(r)')
    plt.title('Galactic Rotation Curve: Evidence for Dark Matter Halo')
    plt.legend()
    plt.grid(True, alpha=0.4)
    plt.tight_layout()
    plt.savefig("results/rotation_curve.png", dpi=300)
    print("Saved results/rotation_curve.png")

    # Combine galaxies
    pos = np.vstack((pos1, pos2))
    vel = np.vstack((vel1, vel2))
    mass = np.concatenate((mass1, mass2))
    n1 = len(mass1)

    core_indices = np.array([0, n1], dtype=np.int64)
    halo_mass = np.array([M_h1, M_h2], dtype=np.float64)
    halo_scale_radius = np.array([a1, a2], dtype=np.float64)

    acc = compute_accelerations(pos, mass, core_indices, halo_mass, halo_scale_radius, G, softening)
    history_pos = []

    print("Running N-Body + Dark Matter Halo simulation...")
    for step in range(n_steps):
        pos, vel, acc = leapfrog_step(pos, vel, acc, mass, core_indices, halo_mass, halo_scale_radius, dt, G, softening)
        if step % save_every == 0:
            history_pos.append(pos.copy())

    # Generate 3D Collision GIF
    fig = plt.figure(figsize=(7, 7), facecolor='black')
    ax = fig.add_subplot(111, projection='3d', facecolor='black')

    def update(frame):
        ax.clear()
        ax.set_facecolor('black')
        p = history_pos[frame]
        ax.scatter(p[1:n1, 0], p[1:n1, 1], p[1:n1, 2], s=1.5, c='#00f2fe', alpha=0.75)
        ax.scatter(p[0, 0], p[0, 1], p[0, 2], s=35, c='white')
        ax.scatter(p[n1+1:, 0], p[n1+1:, 1], p[n1+1:, 2], s=1.5, c='#ff9a44', alpha=0.75)
        ax.scatter(p[n1, 0], p[n1, 1], p[n1, 2], s=30, c='yellow')

        ax.set_xlim(-12, 12)
        ax.set_ylim(-12, 12)
        ax.set_zlim(-12, 12)
        ax.axis('off')
        ax.view_init(elev=25, azim=frame * 0.6)
        ax.set_title(f"Galaxy Merger with Dark Matter Halos (t = {frame*save_every*dt:.1f})", color='white', pad=10)

    anim = FuncAnimation(fig, update, frames=len(history_pos), interval=50)
    anim.save("results/galaxy_collision.gif", writer='pillow', fps=20)
    print("Saved results/galaxy_collision.gif")

if __name__ == "__main__":
    run_simulation()
