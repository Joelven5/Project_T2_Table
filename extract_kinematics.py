import mujoco
import numpy as np

model = mujoco.MjModel.from_xml_path("models/stanford_tidybot/scene_table.xml")
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

ARM_JOINT_NAMES = [f"joint_{i}" for i in range(1, 8)]

print(f"{'joint':>10} {'body':>25} {'body_pos (rel to parent)':>30} {'body_quat':>25} {'joint_axis':>20} {'joint_pos (in body frame)':>25}")
for name in ARM_JOINT_NAMES:
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    body_id = model.jnt_bodyid[jid]
    body_name = model.body(body_id).name

    body_pos = model.body_pos[body_id]
    body_quat = model.body_quat[body_id]
    joint_axis = model.jnt_axis[jid]
    joint_pos = model.jnt_pos[jid]

    print(f"{name:>10} {body_name:>25} {str(body_pos):>30} {str(body_quat):>25} {str(joint_axis):>20} {str(joint_pos):>25}")