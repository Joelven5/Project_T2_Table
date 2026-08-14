"""
Table CBFConfig 

using cbfpy for table avoidance, using the forward kinematics in fk_jax.py and h is the wrists
z height above the table surfac.
"""
import os

os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["JAX_ENABLE_X64"] = "True"
os.environ["JAX_PLATFORMS"] = "cpu"

import os
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["JAX_ENABLE_X64"] = "True"
os.environ["JAX_PLATFORMS"] = "cpu"

import jax.numpy as jnp
from cbfpy import CBFConfig

from fk_jax import all_link_positions

Z_TABLE_SURFACE = 0.32
MARGIN = 0.08


class TableAvoidanceCBFConfig(CBFConfig):
    def __init__(self):
        self.num_joints = 7
        super().__init__(n=self.num_joints, m=self.num_joints)

    def f(self, z):
        return jnp.zeros(self.num_joints)

    def g(self, z):
        return jnp.eye(self.num_joints)

    def h_1(self, z):
        q = z
        link_positions = all_link_positions(q)   # shape (7, 3)
        link_z = link_positions[:, 2]
        return link_z - Z_TABLE_SURFACE - MARGIN  # shape (7,), one barrier per link