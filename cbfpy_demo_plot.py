"""
cbfpy_demo_plot.py

Scripted approach + descent using the cbfpy filter, with a plot to be able to measure cbf performance. 


"""

import os
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["JAX_ENABLE_X64"] = "True"
os.environ["JAX_PLATFORMS"] = "cpu"

import jax
import jax.numpy as jnp
import numpy as np
import mujoco
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import imageio

from cbfpy import CBF
from table_cbf_config import TableAvoidanceCBFConfig, Z_TABLE_SURFACE, MARGIN #config file being used to set up the cbfpy filter.
from fk_jax import all_link_positions 

# ---- cbfpy filter setup ----
config = TableAvoidanceCBFConfig()
cbf = CBF.from_config(config)

@jax.jit
def safety_filter(z, u):
    return cbf.safety_filter(z, u)

# ---- MuJoCo, purely for rendering ----
model = mujoco.MjModel.from_xml_path("models/stanford_tidybot/scene_table.xml")
data = mujoco.MjData(model)
arm_joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"joint_{i}") for i in range(1, 8)]

cam = mujoco.MjvCamera()
mujoco.mjv_defaultFreeCamera(model, cam)
cam.distance = 1.4
cam.azimuth = 120
cam.elevation = -20
cam.lookat = np.array([0.5, 0.0, 0.5])
renderer = mujoco.Renderer(model, height=480, width=640)

# ---- trajectory ----
z = jnp.array([0.0, -0.349, 3.1416, -2.548, 0.0, -0.873, 1.571]) #is just the home position of the arm.
dt = 0.01 #time step per iteration of the simulation.
APPROACH_STEPS = 1500
N_STEPS = 1800

u_approach = jnp.array([0.0, 0.15, 0.0, 0.15, 0.0, 0.05, 0.0])
u_descend = jnp.array([0.0, 0.0, 0.0, 0.0, 0.0, -0.15, 0.0])  # 7 controls the wrist rotation 

time_log, h_log, active_log, frames = [], [], [], []

for step in range(N_STEPS):
    u_nom = u_approach if step < APPROACH_STEPS else u_descend
    u_safe = safety_filter(z, u_nom)
    active = bool(jnp.linalg.norm(u_safe - u_nom) > 1e-4)
    active_log.append(active)
    z = z + u_safe * dt

    link_positions = all_link_positions(z)
    link_z = link_positions[:, 2]
    h = float(jnp.min(link_z - Z_TABLE_SURFACE - MARGIN))
    time_log.append(step * dt)
    h_log.append(h)

    if step % 5 == 0:
        for jid, val in zip(arm_joint_ids, np.array(z)):
            data.qpos[model.jnt_qposadr[jid]] = val
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera=cam)
        sim_img = renderer.render()

        fig, ax = plt.subplots(figsize=(6.4, 4.8), dpi=100)
        ax.plot(time_log, h_log, color="tab:blue", label="h(t) = barrier value")
        ax.axhline(0.0, color="red", linestyle="--", linewidth=1, label="h = 0 (contact boundary)")
        ax.fill_between(
            time_log, min(h_log) - 0.02, max(h_log) + 0.02,
            where=active_log, color="orange", alpha=0.15, label="CBF active"
            )   
        ax.set_xlim(0, N_STEPS * dt)
        ax.set_ylim(min(h_log) - 0.03, max(0.05, max(h_log) + 0.03))
        ax.set_xlabel("time (s)")
        ax.set_ylabel("h (m)")
        ax.set_title("cbfpy: barrier value h(t)")
        ax.legend(loc="upper right", fontsize=9)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.canvas.draw()
        plot_img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
        plt.close(fig)

        if plot_img.shape[0] != sim_img.shape[0]:
            plot_img = np.array(Image.fromarray(plot_img).resize((plot_img.shape[1], sim_img.shape[0])))
        frames.append(np.concatenate([sim_img, plot_img], axis=1))

imageio.mimsave("cbfpy_demo_with_plot.mp4", frames, fps=20)
print("Saved cbfpy_demo_with_plot.mp4")
print(f"min h over run: {min(h_log):.6f}")