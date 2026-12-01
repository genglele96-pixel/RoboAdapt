"""Box payloads for single-environment Panda manipulation experiments."""

import numpy as np
import sapien
from sapien import physx

from mani_skill.utils.building import actors
from mani_skill.utils.scene_builder.table import TableSceneBuilder


PAYLOADS = ("cube", "heavy", "low-friction", "rectangular")


def load_rectangular_payload(env) -> None:
    """Build the PickCube scene with a box of equal mass and height."""
    half_height = env.cube_half_size
    half_size = np.array([1.5 * half_height, 0.8 * half_height, half_height])
    # The default box collision density is 1000 kg/m³. Match the cube mass
    # by adjusting density for the new volume, keeping the box's own inertia.
    density = 1000 * half_height**3 / float(np.prod(half_size))
    env.table_scene = TableSceneBuilder(env, robot_init_qpos_noise=env.robot_init_qpos_noise)
    env.table_scene.build()

    builder = env.scene.create_actor_builder()
    builder.add_box_collision(half_size=half_size, density=density)
    builder.add_box_visual(
        half_size=half_size,
        material=sapien.render.RenderMaterial(base_color=[1, 0, 0, 1]),
    )
    builder.set_initial_pose(sapien.Pose(p=[0, 0, half_height]))
    env.cube = builder.build(name="cube")
    env.goal_site = actors.build_sphere(
        env.scene, radius=env.goal_thresh, color=[0, 1, 0, 1], name="goal_site",
        body_type="kinematic", add_collision=False, initial_pose=sapien.Pose(),
    )
    env._hidden_objects.append(env.goal_site)


def configure_payload(env, payload: str) -> None:
    """Apply the named payload's physical properties to the constructed actor."""
    if payload not in PAYLOADS:
        raise ValueError(f"Unsupported payload {payload!r}")
    if payload == "heavy":
        for body in env.cube._bodies:
            inertia = body.get_inertia()
            body.set_mass(2 * body.get_mass())
            body.set_inertia(2 * inertia)
    elif payload == "low-friction":
        for body in env.cube._bodies:
            for shape in body.get_collision_shapes():
                restitution = shape.get_physical_material().get_restitution()
                shape.set_physical_material(physx.PhysxMaterial(0.15, 0.12, restitution))


def payload_metadata(env) -> dict:
    """Read the box dimensions, rigid-body properties and surface parameters."""
    body = env.cube._bodies[0]
    shape = body.get_collision_shapes()[0]
    material = shape.get_physical_material()
    return {
        "mass_kg": float(body.get_mass()),
        "dimensions_m": (2 * shape.get_half_size()).tolist(),
        "static_friction": float(material.get_static_friction()),
        "dynamic_friction": float(material.get_dynamic_friction()),
        "restitution": float(material.get_restitution()),
        "inertia_kg_m2": body.get_inertia().tolist(),
    }
