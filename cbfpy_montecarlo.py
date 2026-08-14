"""
cbfpy_monte_carlo.py

Randomized Monte Carlo evaluation of the cbfpy-based CBF filter (9-point
protection: 7 arm links + both gripper pads)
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
from table_cbf_config import TableAvoidanceCBFConfig, Z_TABLE_SURFACE, MARGIN
from fk_jax import all_link_positions

config = TableAvoidanceCBFConfig()
cbf = CBF.from_config(config)

@jax.jit
def safety_filter(z, u):
    return cbf.safety_filter(z, u)

# ============================= Trial parameters =========================================
N_TRIALS = 50
STEPS_PER_TRIAL = 3000
dt = 0.01

HOME_QPOS = jnp.array([0.0, -0.349, 3.1416, -2.548, 0.0, -0.873, 1.571])

rng = np.random.default_rng(seed=42)

trial_results = []

#randomizing each trial using the rng object to generate random numbers for the joint speeds and descend speed.

for trial in range(N_TRIALS):
    z = HOME_QPOS

    # heuristic randomized approach, same spirit as the qpsolvers Monte Carlo
    joint2_speed = rng.uniform(0.05, 0.20)
    joint4_speed = rng.uniform(0.05, 0.20)
    joint6_speed = rng.uniform(0.03, 0.15)
    descend_speed = rng.uniform(0.05, 0.20)
    approach_fraction = rng.uniform(0.35, 0.65)
    approach_steps = int(STEPS_PER_TRIAL * approach_fraction)

    u_approach = jnp.array([0.0, joint2_speed, 0.0, joint4_speed, 0.0, joint6_speed, 0.0])
    u_descend = jnp.array([0.0, 0.0, 0.0, 0.0, 0.0, -descend_speed, 0.0])

    h_trace, time_trace = [], []
    ever_active = False

    for step in range(STEPS_PER_TRIAL):
        u_nom = u_approach if step < approach_steps else u_descend
        u_safe = safety_filter(z, u_nom)

        active = bool(jnp.linalg.norm(u_safe - u_nom) > 1e-4)
        if active:
            ever_active = True

        z = z + u_safe * dt

        link_positions = all_link_positions(z)
        link_z = link_positions[:, 2]
        h_now = float(jnp.min(link_z - Z_TABLE_SURFACE - MARGIN))
        h_trace.append(h_now)
        time_trace.append(step * dt)

    trial_results.append({
        "trial": trial,
        "min_h": min(h_trace),
        "ever_active": ever_active,
        "h_trace": h_trace,
        "time_trace": time_trace,
        "joint2_speed": joint2_speed,
        "joint4_speed": joint4_speed,
        "joint6_speed": joint6_speed,
        "descend_speed": descend_speed,
    })

    print(f"trial {trial:2d}: min_h={min(h_trace):+.6f}  active={ever_active}  "
          f"j2={joint2_speed:.3f} j4={joint4_speed:.3f} j6={joint6_speed:.3f} "
          f"descend={descend_speed:.3f}")

# ============================== SUMMARY ==========================================

min_h_all = [r["min_h"] for r in trial_results]
n_failures = sum(1 for h in min_h_all if h < 0)
n_active = sum(1 for r in trial_results if r["ever_active"])

print("\n=== cbfpy Monte Carlo Summary ===")
print(f"trials run:          {N_TRIALS}")
print(f"trials with h < 0:   {n_failures}")
print(f"trials CBF active:   {n_active} / {N_TRIALS}")
print(f"worst-case min h:    {min(min_h_all):.6f}")
print(f"best-case min h:     {max(min_h_all):.6f}")
print(f"mean min h:          {np.mean(min_h_all):.6f}")

# ============================== PLOT ==========================================

plt.figure(figsize=(9, 5))
for r in trial_results:
    color = "tab:red" if r["min_h"] < 0 else "tab:blue"
    alpha = 0.9 if r["min_h"] < 0 else 0.25
    plt.plot(r["time_trace"], r["h_trace"], color=color, alpha=alpha, linewidth=1)

plt.axhline(0.0, color="black", linestyle="--", linewidth=1.2, label="h = 0 (contact boundary)")
plt.xlabel("time (s)")
plt.ylabel("h (m)")
plt.title(f"cbfpy: barrier value across {N_TRIALS} randomized Monte Carlo trials")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("cbfpy_monte_carlo.png", dpi=150)
print("\nSaved cbfpy_monte_carlo.png")