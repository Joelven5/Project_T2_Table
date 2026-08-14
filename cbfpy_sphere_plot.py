"""
cbfpy_sphere_demo_plot.py

Used to plot cbfpy_sphere results and to visualize one trial of the arm swinging towards the sphere with 
forcing the arm to move towards the sphere with a differential IK approach for a forced point for it to try hitting.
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
from table_and_sphere_cbf_config import (
    TableAndSphereCBFConfig, Z_TABLE_SURFACE, TABLE_MARGIN,
    SPHERE_CENTER, SPHERE_RADIUS, SPHERE_MARGIN,
)
from fk_jax import all_link_positions

config = TableAndSphereCBFConfig()
cbf = CBF.from_config(config)

@jax.jit
def safety_filter(z, u):
    return cbf.safety_filter(z, u)

def wrist_position(theta):
    return all_link_positions(theta)[6]   # bracelet_link

wrist_jacobian_fn = jax.jit(jax.jacfwd(wrist_position))

#same idea as the old code from qp so that the arm doesn't freak out at length.
def damped_pinv(J, damping=0.05):
    JJt = J @ J.T
    damped = JJt + (damping ** 2) * np.eye(J.shape[0])
    return J.T @ np.linalg.inv(damped)

#sphere scene setup 
model = mujoco.MjModel.from_xml_path("models/stanford_tidybot/scene_table_sphere.xml")
data = mujoco.MjData(model)
arm_joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"joint_{i}") for i in range(1, 8)]

cam = mujoco.MjvCamera()
mujoco.mjv_defaultFreeCamera(model, cam)
cam.distance = 1.6
cam.azimuth = 120
cam.elevation = -20
cam.lookat = np.array([0.5, 0.1, 0.5])
renderer = mujoco.Renderer(model, height=480, width=640)

z = jnp.array([0.0, -0.349, 3.1416, -2.548, 0.0, -0.873, 1.571]) #home base position
dt = 0.01
N_STEPS = 2000
APPROACH_SPEED = 0.1   # m/s toward the sphere
MAX_QDOT = 1.0

time_log, h_table_log, h_sphere_log, active_log, frames = [], [], [], [], []

#computing direction to the sphere everystep, and plotting it all. 
for step in range(N_STEPS):
    wrist_pos = wrist_position(z)
    direction_to_sphere = SPHERE_CENTER - wrist_pos
    dist_to_sphere = jnp.linalg.norm(direction_to_sphere)
    v_cartesian = (direction_to_sphere / dist_to_sphere) * APPROACH_SPEED

    #This converts the cartesian velocity into the 7 joint velocities that would best produce it using the jacobian. 
    J_wrist = np.array(wrist_jacobian_fn(z))
    u_nom_np = damped_pinv(J_wrist) @ np.array(v_cartesian)

    #max magnitude just incase the simulation freaks out. 
    u_norm = np.linalg.norm(u_nom_np)
    if u_norm > MAX_QDOT:
        u_nom_np = u_nom_np * (MAX_QDOT / u_norm)
    u_nom = jnp.array(u_nom_np)

    #same filter as other demos 
    u_safe = safety_filter(z, u_nom)
    active = bool(jnp.linalg.norm(u_safe - u_nom) > 1e-4)
    active_log.append(active)
    z = z + u_safe * dt

    #just allows for both barriers to be tracked seperately for plotting. 
    link_positions = all_link_positions(z)
    link_z = link_positions[:, 2]
    h_table = float(jnp.min(link_z - Z_TABLE_SURFACE - TABLE_MARGIN))

    dists_to_sphere = jnp.linalg.norm(link_positions - SPHERE_CENTER, axis=1)
    h_sphere = float(jnp.min(dists_to_sphere - SPHERE_RADIUS - SPHERE_MARGIN))

    time_log.append(step * dt)
    h_table_log.append(h_table)
    h_sphere_log.append(h_sphere)

    #diagnostic that was being used during check 
    if 400 <= step <= 700 and step % 20 == 0:
        correction = float(jnp.linalg.norm(u_safe - u_nom))
        print(f"step {step}: h_table={h_table:.4f} h_sphere={h_sphere:.4f} "
            f"active={active} correction={correction:.4f}")

    #plotting stuff. 
    if step % 5 == 0:
        for jid, val in zip(arm_joint_ids, np.array(z)):
            data.qpos[model.jnt_qposadr[jid]] = val
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera=cam)
        sim_img = renderer.render()

        fig, ax = plt.subplots(figsize=(6.4, 4.8), dpi=100)
        ax.plot(time_log, h_table_log, color="tab:blue", label="h_table(t)")
        ax.plot(time_log, h_sphere_log, color="tab:purple", label="h_sphere(t)")
        ax.axhline(0.0, color="red", linestyle="--", linewidth=1, label="h = 0 (contact boundary)")
        ax.fill_between(
            time_log, -0.05, 0.6,
            where=active_log, color="orange", alpha=0.15, label="CBF active"
        )
        ax.set_xlim(0, N_STEPS * dt)
        ax.set_ylim(-0.05, max(0.1, max(max(h_table_log), max(h_sphere_log)) + 0.05))
        ax.set_xlabel("time (s)")
        ax.set_ylabel("h (m)")
        ax.set_title("cbfpy: table + sphere barrier values (differential IK approach)")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.canvas.draw()
        plot_img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
        plt.close(fig)

        if plot_img.shape[0] != sim_img.shape[0]:
            plot_img = np.array(Image.fromarray(plot_img).resize((plot_img.shape[1], sim_img.shape[0])))
        frames.append(np.concatenate([sim_img, plot_img], axis=1))

imageio.mimsave("cbfpy_sphere_with_plot.mp4", frames, fps=20)
print("Saved cbfpy_sphere_with_plot.mp4")
print(f"min h_table over run: {min(h_table_log):.6f}")
print(f"min h_sphere over run: {min(h_sphere_log):.6f}")