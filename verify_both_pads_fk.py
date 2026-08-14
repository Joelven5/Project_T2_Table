"""verify_both_pads_fk.py"""
import mujoco
import numpy as np
import jax.numpy as jnp
from fk_jax import all_link_positions

model = mujoco.MjModel.from_xml_path("models/stanford_tidybot/scene_table.xml")
data = mujoco.MjData(model)
arm_joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"joint_{i}") for i in range(1, 8)]
right_pad_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_pad")
left_pad_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_pad")

rng = np.random.default_rng(2)
for trial in range(5):
    theta = rng.uniform(-1.0, 1.0, size=7)
    for jid, val in zip(arm_joint_ids, theta):
        data.qpos[model.jnt_qposadr[jid]] = val
    mujoco.mj_forward(model, data)

    mj_right = data.xpos[right_pad_id]
    mj_left = data.xpos[left_pad_id]
    jax_positions = np.array(all_link_positions(jnp.array(theta)))
    jax_right, jax_left = jax_positions[-2], jax_positions[-1]

    diff_right = np.linalg.norm(mj_right - jax_right)
    diff_left = np.linalg.norm(mj_left - jax_left)
    print(f"trial {trial}: diff_right={diff_right:.6f}  diff_left={diff_left:.6f}")