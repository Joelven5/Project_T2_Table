"""
sphere_cbf_config.py

cbfpy CBFConfig for sphere obstacle avoidance, protecting all 9 points
(7 arm links + 2 gripper pads). Matches the derivation:

  h_i(x) = ||p_i(x) - c|| - r - margin
  n_i    = (p_i(x) - c) / ||p_i(x) - c||     (unit vector, center -> point)
  Lf h_i = 0                                  (zero drift)
  Lg h_i = n_i^T J_i(x)

  CBF condition:  n_i^T J_i(x) . u  >=  -alpha * h_i(x)   for i = 1..9
"""


import os
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["JAX_ENABLE_X64"] = "True"
os.environ["JAX_PLATFORMS"] = "cpu"

import jax.numpy as jnp
from cbfpy import CBFConfig

from fk_jax import all_link_positions

SPHERE_CENTER = jnp.array([0.6, 0.15, 0.6])   # match wherever you place it in the XML
SPHERE_RADIUS = 0.05
SPHERE_MARGIN = 0.05
def alpha(self, h, *args, **kwargs):
    return 5.0 * h   # chosen alpha value


class SphereAvoidanceCBFConfig(CBFConfig):
    def __init__(self):
        self.num_joints = 7
        super().__init__(n=self.num_joints, m=self.num_joints)

    def f(self, z):
        return jnp.zeros(self.num_joints)

    def g(self, z):
        return jnp.eye(self.num_joints)

    def h_1(self, z):
        q = z
        link_positions = all_link_positions(q)   # shape (9, 3)

        # h_i(x) = ||p_i(x) - c|| - r - margin, one row per protected point
        dists_to_center = jnp.linalg.norm(link_positions - SPHERE_CENTER, axis=1)
        h_sphere = dists_to_center - SPHERE_RADIUS - SPHERE_MARGIN   # shape (9,)

        return h_sphere