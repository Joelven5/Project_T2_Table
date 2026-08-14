import mujoco
model = mujoco.MjModel.from_xml_path("models/stanford_tidybot/scene_table_sphere.xml")
for name in ["right_pad1", "right_pad2", "left_pad1", "left_pad2"]:
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
    if gid < 0:
        print(name, "not found")
        continue
    print(name, "geom type:", model.geom_type[gid], "size:", model.geom_size[gid])