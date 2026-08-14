"""
Scripted descent toward the table using the cbfpy filter, logging h(t)
to confirm the barrier holds -- same validation as plot_cbf_SI.py did
for the qpsolvers implementation.

"""

import os
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["JAX_ENABLE_X64"] = "True"
os.environ["JAX_PLATFORMS"] = "cpu"

import jax
import jax.numpy as jnp
import numpy as np

from cbfpy import CBF
from table_cbf_config import TableAvoidanceCBFConfig, Z_TABLE_SURFACE, MARGIN
from fk_jax import wrist_position

config = TableAvoidanceCBFConfig()
cbf = CBF.from_config(config)

@jax.jit
def safety_filter(z, u):
    return cbf.safety_filter(z, u)

z = jnp.array([0.0, -0.349, 3.1416, -2.548, 0.0, -0.873, 1.571])
dt = 0.01
N_STEPS = 2000

# crude nominal: drive joint 4 (elbow) to push the wrist downward
u_nom = jnp.array([0.0, 0.15, 0.0, 0.15, 0.0, 0.1, 0.0])

h_log = []
for step in range(N_STEPS):
    u_safe = safety_filter(z, u_nom)
    z = z + u_safe * dt

    wrist_z = wrist_position(z)[2]
    h = wrist_z - Z_TABLE_SURFACE - MARGIN
    h_log.append(float(h))

    if step % 200 == 0:
        print(f"step {step}: h={h:.4f}")

print(f"\nmin h over run: {min(h_log):.6f}")