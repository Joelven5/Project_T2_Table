"""
cbfpy_combined_monte_carlo.py
"""

import os
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["JAX_ENABLE_X64"] = "True"
os.environ["JAX_PLATFORMS"] = "cpu"

import jax
import jax.numpy as jnp
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cbfpy import CBF
from table_and_sphere_cbf_config import (
    TableAndSphereCBFConfig, Z_TABLE_SURFACE, TABLE_MARGIN,
    SPHERE_CENTER, SPHERE_RADIUS, SPHERE_MARGIN,
)
from fk_jax import all_link_positions

#same building blocks just combined with the montecarlo stuff now 

config = TableAndSphereCBFConfig()
cbf = CBF.from_config(config)

@jax.jit
def safety_filter(z, u):
    return cbf.safety_filter(z, u)

def wrist_position(theta):
    return all_link_positions(theta)[6]

wrist_jacobian_fn = jax.jit(jax.jacfwd(wrist_position))

#to stop simulation freakouts 
def damped_pinv(J, damping=0.05):
    JJt = J @ J.T
    damped = JJt + (damping ** 2) * np.eye(J.shape[0])
    return J.T @ np.linalg.inv(damped)

HOME_QPOS = jnp.array([0.0, -0.349, 3.1416, -2.548, 0.0, -0.873, 1.571]) #home position

#not as many trials so that I could get the plots done in time. 
N_TRIALS = 20
STEPS_PER_TRIAL = 800
dt = 0.01
MAX_QDOT = 1.0

rng = np.random.default_rng(seed=7)

trial_results = []

for trial in range(N_TRIALS):
    z = HOME_QPOS

    # randomize a target point near the sphere 
    # angles/offsets each trial, so trajectories can vary and we can see if the CBF is robust to different approaches
    offset = rng.uniform(-0.08, 0.08, size=3)
    target = np.array(SPHERE_CENTER) + offset
    approach_speed = rng.uniform(0.05, 0.15)

    h_table_trace, h_sphere_trace, time_trace = [], [], []
    ever_active = False

    #same logic as the single sphere
    for step in range(STEPS_PER_TRIAL):
        wrist_pos = np.array(wrist_position(z))
        direction = target - wrist_pos
        dist = np.linalg.norm(direction)
        if dist < 1e-6:
            v_cartesian = np.zeros(3)
        else:
            v_cartesian = (direction / dist) * approach_speed

        J_wrist = np.array(wrist_jacobian_fn(z))
        u_nom_np = damped_pinv(J_wrist) @ v_cartesian

        u_norm = np.linalg.norm(u_nom_np)
        if u_norm > MAX_QDOT:
            u_nom_np = u_nom_np * (MAX_QDOT / u_norm)
        u_nom = jnp.array(u_nom_np)

        u_safe = safety_filter(z, u_nom)
        active = bool(jnp.linalg.norm(u_safe - u_nom) > 1e-4)
        if active:
            ever_active = True
        z = z + u_safe * dt

        link_positions = all_link_positions(z)
        link_z = link_positions[:, 2]
        h_table = float(jnp.min(link_z - Z_TABLE_SURFACE - TABLE_MARGIN))

        dists_to_sphere = jnp.linalg.norm(link_positions - SPHERE_CENTER, axis=1)
        h_sphere = float(jnp.min(dists_to_sphere - SPHERE_RADIUS - SPHERE_MARGIN))

        time_trace.append(step * dt)
        h_table_trace.append(h_table)
        h_sphere_trace.append(h_sphere)

    trial_results.append({
        "trial": trial,
        "min_h_table": min(h_table_trace),
        "min_h_sphere": min(h_sphere_trace),
        "ever_active": ever_active,
        "time_trace": time_trace,
        "h_table_trace": h_table_trace,
        "h_sphere_trace": h_sphere_trace,
        "target": target,
        "approach_speed": approach_speed,
    })

    print(f"trial {trial:2d}: min_h_table={min(h_table_trace):+.6f}  "
          f"min_h_sphere={min(h_sphere_trace):+.6f}  active={ever_active}  "
          f"speed={approach_speed:.3f}")

# ============================== SUMMARY ==========================================

min_table_all = [r["min_h_table"] for r in trial_results]
min_sphere_all = [r["min_h_sphere"] for r in trial_results]
n_table_failures = sum(1 for h in min_table_all if h < 0)
n_sphere_failures = sum(1 for h in min_sphere_all if h < 0)
n_active = sum(1 for r in trial_results if r["ever_active"])

print("\n=== cbfpy Combined (Table + Sphere) Monte Carlo Summary ===")
print(f"trials run:                {N_TRIALS}")
print(f"trials with h_table < 0:   {n_table_failures}")
print(f"trials with h_sphere < 0:  {n_sphere_failures}")
print(f"trials CBF active:         {n_active} / {N_TRIALS}")
print(f"worst-case min h_table:    {min(min_table_all):.6f}")
print(f"worst-case min h_sphere:   {min(min_sphere_all):.6f}")

# ============================== PLOT ==========================================

fig, axs = plt.subplots(1, 2, figsize=(13, 5))

for r in trial_results:
    color = "tab:red" if r["min_h_table"] < 0 else "tab:blue"
    alpha = 0.9 if r["min_h_table"] < 0 else 0.25
    axs[0].plot(r["time_trace"], r["h_table_trace"], color=color, alpha=alpha, linewidth=1)

    color2 = "tab:red" if r["min_h_sphere"] < 0 else "tab:purple"
    alpha2 = 0.9 if r["min_h_sphere"] < 0 else 0.25
    axs[1].plot(r["time_trace"], r["h_sphere_trace"], color=color2, alpha=alpha2, linewidth=1)

for ax, title in zip(axs, ["h_table across trials", "h_sphere across trials"]):
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.2)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("h (m)")
    ax.set_title(title)
    ax.grid(alpha=0.3)

fig.suptitle(f"cbfpy: combined table+sphere barrier across {N_TRIALS} randomized trials")
fig.tight_layout()
fig.savefig("cbfpy_combined_monte_carlo.png", dpi=150)
print("\nSaved cbfpy_combined_monte_carlo.png")