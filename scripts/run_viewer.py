from flygym import Simulation
from flygym.anatomy import (
    ActuatedDOFPreset,
    AxisOrder,
    ContactBodiesPreset,
    JointPreset,
    Skeleton,
)
from flygym.compose import ActuatorType, FlatGroundWorld, KinematicPosePreset
from flygym.compose.fly import NeuroMechFly
from flygym.rendering import launch_interactive_viewer
from flygym.utils.math import Rotation3D

# 1. Тело и все биологические суставы (126 DOF: ноги, крылья, голова, брюшко, усики и т.д.)
skeleton = Skeleton(
    joint_preset=JointPreset.ALL_BIOLOGICAL,
    axis_order=AxisOrder.ROLL_PITCH_YAW,
)
neutral_pose = KinematicPosePreset.NEUTRAL

fly = NeuroMechFly()
fly.add_joints(skeleton, neutral_pose=neutral_pose)

# 2. Актуаторы на ВСЕ суставы тела
if hasattr(ActuatedDOFPreset, "ALL"):
    actuated = skeleton.get_actuated_dofs_from_preset(ActuatedDOFPreset.ALL)
else:
    actuated = fly.get_jointdofs_order()

fly.add_actuators(actuated, actuator_type="position", kp=30, neutral_input=neutral_pose)

fly.colorize()
camera = fly.add_tracking_camera()

# 3. Мир и размещение мухи
world = FlatGroundWorld()
world.add_fly(
    fly,
    [0, 0, 0.85],
    Rotation3D(format="quat", values=[1, 0, 0, 0]),
    bodysegs_with_ground_contact=ContactBodiesPreset.LEGS_THORAX_ABDOMEN_HEAD,
)

# 4. Инициализация симуляции
sim = Simulation(world)
name = fly.name

all_dofs = [str(d) for d in fly.get_jointdofs_order()]
actuated_dofs = [str(d) for d in fly.get_actuated_jointdofs_order(ActuatorType.POSITION)]
actuated_idx = [all_dofs.index(d) for d in actuated_dofs]
neutral_action = sim.get_joint_angles(name)[actuated_idx].copy()

print("Имя мухи:", name)
print("Всего суставов:", len(all_dofs))
print("Управляемых суставов (всё тело):", len(actuated_dofs))

try:
    # 5. Стабилизация позы перед запуском
    sim.set_actuator_inputs(name, ActuatorType.POSITION, neutral_action)
    for _ in range(300):
        sim.step()

    # Уменьшаем силу захвата мышкой под масштаб 1 мг мухи
    sim.mj_model.vis.map.force = 1e-8

    print("Запускаем интерактивный просмотрщик...")
    launch_interactive_viewer(
        sim.mj_model,
        sim.mj_data,
        init_keyframe=None,
    )
finally:
    sim.close()
    print("Симуляция завершена.")