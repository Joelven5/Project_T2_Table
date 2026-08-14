"""
table_and_sphere_cbf_config.py

CBF Config from my notes being used to setup the config needed for the cbf.
"""

import os
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["JAX_ENABLE_X64"] = "True"
os.environ["JAX_PLATFORMS"] = "cpu"

import jax.numpy as jnp
from cbfpy import CBFConfig

from fk_jax import all_link_positions

#============================== Parameters ==========================
Z_TABLE_SURFACE = 0.32
TABLE_MARGIN = 0.08

SPHERE_CENTER = jnp.array([0.6, 0.15, 0.6])
SPHERE_RADIUS = 0.05
SPHERE_MARGIN = 0.1 #bigger margin as I was having issues with the outside geomoetry of the gripper 

ALPHA = 5.0   # single scalar, factored out of the giant 

#============================= CBFConfig ==========================

class TableAndSphereCBFConfig(CBFConfig):
    def __init__(self):
        self.num_joints = 7
        super().__init__(n=self.num_joints, m=self.num_joints)

    def f(self, z):
        return jnp.zeros(self.num_joints) #zero defines this function as well zero since there is no drift in the system.

    def g(self, z):
        return jnp.eye(self.num_joints) #eye defines this function as well since the control input is directly applied to the joint velocities as an identity matrix.

    def h_1(self, z):
        q = z #z is cbfpys name for the state so we just assign it to q for clarity.
        link_positions = all_link_positions(q)   # (9, 3)

        # h_table,i(x) = z_i - Z_TABLE_SURFACE - table_margin
        link_z = link_positions[:, 2]
        h_table = link_z - Z_TABLE_SURFACE - TABLE_MARGIN            # (9,)

        # h_sphere,i(x) = ||p_i - c|| - r - sphere_margin
        dists_to_center = jnp.linalg.norm(link_positions - SPHERE_CENTER, axis=1)
        h_sphere = dists_to_center - SPHERE_RADIUS - SPHERE_MARGIN   # (9,)

        # G_combined = [G_table; G_sphere], h_bound_combined = [h_table; h_sphere]
        return jnp.concatenate([h_table, h_sphere])   # just returns the 18 row vector of the combined h values for the table and sphere.

    def alpha(self, h, *args, **kwargs):
        # single ALPHA factored out across all 18 rows 
        return ALPHA * h