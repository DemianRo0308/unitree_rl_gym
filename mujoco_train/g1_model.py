"""Builds MuJoCo models of the G1 12-DoF robot for training and for viewing.

The original resources/robots/g1_description/{scene,g1_12dof}.xml is left untouched; this
module rewrites it in memory:
  - training model: no meshes at all (the mesh assets are ~80 MB and mesh collisions are
    the slowest part of a step). Collision is feet spheres (from the original file) plus
    a few capsules for pelvis / thighs / shins, so the legs can still hit each other and
    a fall still lands on the pelvis.
  - viewing model: same collision geometry, plus the original visual meshes and scene.
"""
import os
import re

import mujoco

from legged_gym import LEGGED_GYM_ROOT_DIR

G1_DIR = os.path.join(LEGGED_GYM_ROOT_DIR, "resources", "robots", "g1_description")

_CAPSULE = '<geom type="capsule" fromto="{}" size="{}" rgba="0.9 0.4 0.2 {}" group="3"/>'
# (joint line to insert after, capsule fromto, radius)
_EXTRA_COLLISION = [
    ('name="floating_base_joint"', "0 -0.07 -0.02 0 0.07 -0.02", 0.09),
    ('name="left_hip_yaw_joint"', "0 0 0 -0.078 0.002 -0.177", 0.05),
    ('name="right_hip_yaw_joint"', "0 0 0 -0.078 -0.002 -0.177", 0.05),
    ('name="left_knee_joint"', "0 0 -0.05 0 0 -0.25", 0.04),
    ('name="right_knee_joint"', "0 0 -0.05 0 0 -0.25", 0.04),
]


def _robot_xml(visual):
    lines = []
    for line in open(os.path.join(G1_DIR, "g1_12dof.xml")).read().splitlines():
        is_mesh_geom = "<geom" in line and 'type="mesh"' in line
        is_visual = 'contype="0" conaffinity="0"' in line
        if is_mesh_geom and not (visual and is_visual):
            continue
        lines.append(line)
        for anchor, fromto, size in _EXTRA_COLLISION:
            if "<joint" in line and anchor in line:
                indent = line[: len(line) - len(line.lstrip())]
                lines.append(indent + _CAPSULE.format(fromto, size, 0 if visual else 1))
    xml = "\n".join(lines).replace('meshdir="meshes/"', f'meshdir="{os.path.join(G1_DIR, "meshes")}/"')
    # drop mesh assets nobody references any more
    used = set(re.findall(r'mesh="([^"]+)"', xml.split("<worldbody>")[1]))
    xml = "\n".join(
        l for l in xml.splitlines()
        if not (l.strip().startswith("<mesh ") and re.search(r'name="([^"]+)"', l).group(1) not in used)
    )
    return xml.split('<mujoco model="g1_12dof">', 1)[1].rsplit("</mujoco>", 1)[0]


def build_model(visual=False):
    scene = open(os.path.join(G1_DIR, "scene.xml")).read()
    if not visual:
        scene = "\n".join(l for l in scene.splitlines() if 'type="skybox"' not in l)
    scene = scene.replace('<include file="g1_12dof.xml"/>', _robot_xml(visual))
    return mujoco.MjModel.from_xml_string(scene)
