"""
cbfpy_teleop.py

full teleoperation same style as with qpsolvers
"""

import os
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["JAX_ENABLE_X64"] = "True"
os.environ["JAX_PLATFORMS"] = "cpu"

import time
import jax
import jax.numpy as jnp
import numpy as np
import mujoco
import mujoco.viewer

from cbfpy import CBF
from table_cbf_config import TableAvoidanceCBFConfig, Z_TABLE_SURFACE, MARGIN
from fk_jax import forward_kinematics, all_link_positions

# ============================== CBF SETUP ==================================

config = TableAvoidanceCBFConfig()
cbf = CBF.from_config(config)

@jax.jit
def safety_filter(z, u):
    return cbf.safety_filter(z, u)


def damped_pinv(J, damping=0.05):
    """Damped least-squares pseudo-inverse -- prevents qdot from exploding
    near kinematic singularities, same as the qpsolvers version."""
    JJt = J @ J.T
    damped = JJt + (damping ** 2) * np.eye(J.shape[0])
    return J.T @ np.linalg.inv(damped)


def wrist_jacobian_numeric(z, eps=1e-6):
    """Numerical Jacobian of the wrist position w.r.t. joint angles,
    via central differences on the verified forward_kinematics function.
    (Could also use jax.jacfwd(wrist_position)(z) for the exact analytic
    Jacobian -- this numeric version is a simple, dependency-light option.)"""
    z_np = np.array(z)
    J = np.zeros((3, 7))
    base = np.array(forward_kinematics(jnp.array(z_np))[:3, 3])
    for i in range(7):
        z_perturbed = z_np.copy()
        z_perturbed[i] += eps
        pos_perturbed = np.array(forward_kinematics(jnp.array(z_perturbed))[:3, 3])
        J[:, i] = (pos_perturbed - base) / eps
    return J

# ============================== TELEOP ======================================

class KeyboardTeleop:
    """Toggle-style directional control -- press a direction to start moving
    that way, press again (or a different direction) to change it, press
    STOP_KEY to halt."""

    KEY_MAP = {
        328: np.array([0.0, 0.0, 1.0]),    # numpad 8, up
        322: np.array([0.0, 0.0, -1.0]),   # numpad 2, down (toward table)
        324: np.array([0.0, 1.0, 0.0]),    # numpad 4, left
        326: np.array([0.0, -1.0, 0.0]),   # numpad 6, right
        327: np.array([1.0, 0.0, 0.0]),    # numpad 7, forward
        329: np.array([-1.0, 0.0, 0.0]),   # numpad 9, back
    }
    STOP_KEY = 325  # numpad 5
    SPEED = 0.1     # m/s

    def __init__(self):
        self.active_direction = np.zeros(3)

    def key_callback(self, keycode):
        if keycode == self.STOP_KEY:
            self.active_direction = np.zeros(3)
        elif keycode in self.KEY_MAP:
            self.active_direction = self.KEY_MAP[keycode]

    def cartesian_velocity(self):
        return self.active_direction * self.SPEED

# ============================== MUJOCO, RENDERING ONLY =========================

model = mujoco.MjModel.from_xml_path("models/stanford_tidybot/scene_table.xml")
data = mujoco.MjData(model)
arm_joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"joint_{i}") for i in range(1, 8)]

# ============================== LIVE LOOP =======================================

HOME_QPOS = np.array([0.0, -0.349, 3.1416, -2.548, 0.0, -0.873, 1.571])
for jid, val in zip(arm_joint_ids, HOME_QPOS):
    data.qpos[model.jnt_qposadr[jid]] = val
mujoco.mj_forward(model, data)

z = jnp.array(HOME_QPOS)
dt = 0.01
MAX_QDOT = 1.0

teleop = KeyboardTeleop()
viewer = mujoco.viewer.launch_passive(model, data, key_callback=teleop.key_callback)

print("Controls: 8/2 = up/down, 4/6 = left/right, 7/9 = forward/back, 5 = stop")
print("Try 2 to drive the wrist down through the table -- the CBF should hold it.")

while viewer.is_running():
    step_start = time.time()

    v_cartesian = teleop.cartesian_velocity()
    J_wrist = wrist_jacobian_numeric(z)
    u_nom_np = damped_pinv(J_wrist) @ v_cartesian

    u_norm = np.linalg.norm(u_nom_np)
    if u_norm > MAX_QDOT:
        u_nom_np = u_nom_np * (MAX_QDOT / u_norm)

    u_nom = jnp.array(u_nom_np)
    u_safe = safety_filter(z, u_nom)
    z = z + u_safe * dt

    z_np = np.array(z)
    for jid, val in zip(arm_joint_ids, z_np):
        data.qpos[model.jnt_qposadr[jid]] = val
    mujoco.mj_forward(model, data)

    viewer.sync()

    elapsed = time.time() - step_start
    if elapsed < dt:
        time.sleep(dt - elapsed)

viewer.close()