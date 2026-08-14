"""
fk_jax.py

Forward kinematics for the 7-DOF arm + gripper, implemented in JAX
for use in cbfpy's CBFConfig. The gripper is modeled as two separate
chains (right and left) that branch off the bracelet_link. 
"""

import jax.numpy as jnp

# ============================== ARM CHAIN ======================================

# (body_pos, body_quat) for each of the 7 arm joints, in order.
# All arm joint axes are local z.
LINKS = [
    (jnp.array([0.0, 0.0, 0.15643]),          jnp.array([0.0, 1.0, 0.0, 0.0])),
    (jnp.array([0.0, 0.005375, -0.12838]),    jnp.array([0.70710678, 0.70710678, 0.0, 0.0])),
    (jnp.array([0.0, -0.21038, -0.006375]),   jnp.array([0.70710678, -0.70710678, 0.0, 0.0])),
    (jnp.array([0.0, 0.006375, -0.21038]),    jnp.array([0.70710678, 0.70710678, 0.0, 0.0])),
    (jnp.array([0.0, -0.20843, -0.006375]),   jnp.array([0.70710678, -0.70710678, 0.0, 0.0])),
    (jnp.array([0.0, 0.00017505, -0.10593]),  jnp.array([0.70710678, 0.70710678, 0.0, 0.0])),
    (jnp.array([0.0, -0.10593, -0.00017505]), jnp.array([0.70710678, -0.70710678, 0.0, 0.0])),
]

BASE_OFFSET_POS = jnp.array([0.0, 0.0, 0.335])
BASE_OFFSET_QUAT = jnp.array([1.0, 0.0, 0.0, 0.0])

# ============================== GRIPPER CHAIN ==================================

# Shared mount: bracelet_link -> base (both pads branch off this)
GRIPPER_BASE_POS = jnp.array([0.0, 0.0, -0.06149039])
GRIPPER_BASE_QUAT = jnp.array([0.0, -0.70710678, 0.70710678, 0.0])

# Right chain: base -> right_spring_link -> right_follower -> right_pad
RIGHT_GRIPPER_LINKS = [
    # (body_pos, body_quat, rot_fn, joint_pos_in_body)
    (jnp.array([0.0, 0.0132, 0.0609]), jnp.array([1.0, 0.0, 0.0, 0.0]), None, jnp.array([0.0, 0.0, 0.0])),
    (jnp.array([0.0, 0.055, 0.0375]),  jnp.array([1.0, 0.0, 0.0, 0.0]), None, jnp.array([0.0, -0.018, 0.0065])),
]
RIGHT_PAD_OFFSET = jnp.array([0.0, -0.0189, 0.01352])
RIGHT_GRIPPER_JOINT_ANGLES = jnp.array([0.0, 0.0])  # right_spring_link_joint, right_follower_joint -- rest state

# Left chain: base -> left_spring_link -> left_follower -> left_pad
LEFT_GRIPPER_LINKS = [
    (jnp.array([0.0, -0.0132, 0.0609]), jnp.array([0.0, 0.0, 0.0, 1.0]), None, jnp.array([0.0, 0.0, 0.0])),
    (jnp.array([0.0, 0.055, 0.0375]),   jnp.array([1.0, 0.0, 0.0, 0.0]), None, jnp.array([0.0, -0.018, 0.0065])),
]
LEFT_PAD_OFFSET = jnp.array([0.0, -0.0189, 0.01352])
LEFT_GRIPPER_JOINT_ANGLES = jnp.array([0.0, 0.0])  # left_spring_link_joint, left_follower_joint -- rest state

# ============================== MATH HELPERS ===================================

#converts quaternion to a 3xr matrix where w is the scalar part and x,y,z are the vector parts. 
def quat_to_matrix(q):
    """MuJoCo quaternion convention: (w, x, y, z) -> 3x3 rotation matrix."""
    w, x, y, z = q
    return jnp.array([
        [1 - 2*(y**2 + z**2),     2*(x*y - z*w),         2*(x*z + y*w)],
        [2*(x*y + z*w),           1 - 2*(x**2 + z**2),   2*(y*z - x*w)],
        [2*(x*z - y*w),           2*(y*z + x*w),         1 - 2*(x**2 + y**2)],
    ])

#rotz and rotx are just for a rotation of angle hteta about the local z axis or x axis since every arm joint rotates about local z axis
#and the gripper joints rotate about a local x axis. 
def rotz(theta):
    c, s = jnp.cos(theta), jnp.sin(theta)
    return jnp.array([
        [c, -s, 0.0],
        [s,  c, 0.0],
        [0.0, 0.0, 1.0],
    ])


def rotx(theta):
    c, s = jnp.cos(theta), jnp.sin(theta)
    return jnp.array([
        [1.0, 0.0, 0.0],
        [0.0, c, -s],
        [0.0, s, c],
    ])

#lets us pack a 3x3 rotation matrix and a 3x1 translation vector into a 4x4 homogeneous transformation matrix.
def homogeneous(R, t):
    """Pack a rotation matrix R and translation vector t into a 4x4 transform."""
    T = jnp.eye(4)
    T = T.at[:3, :3].set(R)
    T = T.at[:3, 3].set(t)
    return T

# ============================== ARM FK =========================================

#Starts at the base of the arm then loops through all 7 joints step by step. 
def forward_kinematics(theta):
    """theta: 7 arm joint angles. Returns bracelet_link's 4x4 world transform."""
    R_base = quat_to_matrix(BASE_OFFSET_QUAT)
    T = homogeneous(R_base, BASE_OFFSET_POS)
    for i in range(7):
        body_pos, body_quat = LINKS[i]
        R_fixed = quat_to_matrix(body_quat)
        T_fixed = homogeneous(R_fixed, body_pos)
        T_joint = homogeneous(rotz(theta[i]), jnp.zeros(3))
        T = T @ T_fixed @ T_joint
    return T

#pulls the xyz position of the bracelet_link from the 4x4 homogeneous transformation matrix returned by forward_kinematics.
def wrist_position(theta):
    """Convenience: bracelet_link's xyz position only."""
    return forward_kinematics(theta)[:3, 3]

# ============================== GRIPPER FK ======================================

#gripper mechanism is its own little sub chain hanging off the bracelet link and the 
# right and left pads are each their own sub chain hanging off the gripper mechanism.
def _gripper_pad_position(T_bracelet, gripper_links, joint_angles, pad_offset):
    """Shared chain logic for either gripper pad, given the pre-built link list."""
    R_base = quat_to_matrix(GRIPPER_BASE_QUAT)
    T = T_bracelet @ homogeneous(R_base, GRIPPER_BASE_POS)

    for i in range(2):
        body_pos, body_quat, _, joint_pos = gripper_links[i]
        R_fixed = quat_to_matrix(body_quat)
        T_fixed = homogeneous(R_fixed, body_pos)

        T_to_joint = homogeneous(jnp.eye(3), joint_pos)
        T_rot = homogeneous(rotx(joint_angles[i]), jnp.zeros(3))
        T_back = homogeneous(jnp.eye(3), -joint_pos)
        T_joint = T_to_joint @ T_rot @ T_back

        T = T @ T_fixed @ T_joint

    T_pad = T @ homogeneous(jnp.eye(3), pad_offset)
    return T_pad[:3, 3]


def right_pad_position(theta, T_bracelet):
    return _gripper_pad_position(T_bracelet, RIGHT_GRIPPER_LINKS, RIGHT_GRIPPER_JOINT_ANGLES, RIGHT_PAD_OFFSET)


def left_pad_position(theta, T_bracelet):
    return _gripper_pad_position(T_bracelet, LEFT_GRIPPER_LINKS, LEFT_GRIPPER_JOINT_ANGLES, LEFT_PAD_OFFSET)

# ============================== COMBINED =========================================

#returns the world-frame position of every protected point: 7 arm links + both gripper pads.
def all_link_positions(theta):
    """World-frame position of every protected point: 7 arm links + both
    gripper pads. Shape (9, 3)."""
    positions = []
    R_base = quat_to_matrix(BASE_OFFSET_QUAT)
    T = homogeneous(R_base, BASE_OFFSET_POS)
    for i in range(7):
        body_pos, body_quat = LINKS[i]
        R_fixed = quat_to_matrix(body_quat)
        T_fixed = homogeneous(R_fixed, body_pos)
        T_joint = homogeneous(rotz(theta[i]), jnp.zeros(3))
        T = T @ T_fixed @ T_joint
        positions.append(T[:3, 3])

    positions.append(right_pad_position(theta, T))
    positions.append(left_pad_position(theta, T))

    return jnp.stack(positions)