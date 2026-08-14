"""verify_combined_barrier.py"""
import jax.numpy as jnp
from table_and_sphere_cbf_config import TableAndSphereCBFConfig

config = TableAndSphereCBFConfig()
home = jnp.array([0.0, -0.349, 3.1416, -2.548, 0.0, -0.873, 1.571])

h_vals = config.h_1(home)
print("total barrier rows:", h_vals.shape)          # expect (18,)
print("table rows (0-8):", h_vals[:9])
print("sphere rows (9-17):", h_vals[9:])