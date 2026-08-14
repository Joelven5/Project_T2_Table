"""
verify_fk.py

Just acts as a check to make sure fk_jax.py is correct. It is not used in the CBF code itself. 
"""

import mujoco
import numpy as np
import jax.numpy as jnp

from fk_jax import wrist_position

model = mujoco.MjModel.from_xml_path("models/stanford_tidybot/scene_table.xml")
data = mujoco.MjData(model)

arm_joint_ids = [
    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"joint_{i}") for i in range(1, 8)
]
bracelet_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "bracelet_link")


gen3_base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gen3/base_link")
print("body_pos:", model.body_pos[gen3_base_id])
print("body_quat:", model.body_quat[gen3_base_id])

rng = np.random.default_rng(0)

for trial in range(5):
    theta = rng.uniform(-3.0, 3.0, size=7)

    for jid, val in zip(arm_joint_ids, theta):
        data.qpos[model.jnt_qposadr[jid]] = val
    mujoco.mj_forward(model, data)

    mujoco_pos = data.xpos[bracelet_body_id]
    jax_pos = np.array(wrist_position(jnp.array(theta)))

    diff = np.linalg.norm(mujoco_pos - jax_pos)
    print(f"trial {trial}: mujoco={mujoco_pos}  jax={jax_pos}  diff={diff:.8f}")