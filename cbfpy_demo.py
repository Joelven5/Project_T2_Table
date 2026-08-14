"""
run_cbfpy_demo.py

Smoke test: use cbfpy's CBF + TableAvoidanceCBFConfig to filter a nominal
joint velocity command, same concept as filter_command() in cbf_core.py,
but with cbfpy handling the QP assembly and JAX handling the gradient.
"""

import os

os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["JAX_ENABLE_X64"] = "True"
os.environ["JAX_PLATFORMS"] = "cpu"

import jax
import jax.numpy as jnp
from cbfpy import CBF

from table_cbf_config import TableAvoidanceCBFConfig

config = TableAvoidanceCBFConfig()
cbf = CBF.from_config(config)

z = jnp.array([0.0, -0.349, 3.1416, -2.548, 0.0, -0.873, 1.571])
u_nom = jnp.array([0.0, 0.15, 0.0, 0.15, 0.0, 0.1, 0.0])

@jax.jit
def safety_filter(z, u):
    return cbf.safety_filter(z, u)

u_safe = safety_filter(z, u_nom)
print("u_nom: ", u_nom)
print("u_safe:", u_safe)