from flygym.rendering import launch_interactive_viewer
from flygym import Simulation
from flygym.anatomy import (
    AxisOrder, JointPreset, Skeleton,
    ActuatedDOFPreset, ContactBodiesPreset,
)
from flygym.compose import FlatGroundWorld, KinematicPosePreset, ActuatorType
from flygym.compose.fly import Fly
from flygym.utils.math import Rotation3D

# 1. тело + суставы
skeleton = Skeleton(
    joint_preset=JointPreset.ALL_BIOLOGICAL,
    axis_order=AxisOrder.ROLL_PITCH_YAW,
)
neutral_pose = KinematicPosePreset.NEUTRAL

fly = Fly()
fly.add_joints(skeleton, neutral_pose=neutral_pose)

# 2. актуаторы (управляемые суставы ног)
actuated = skeleton.get_actuated_dofs_from_preset(ActuatedDOFPreset.LEGS_ACTIVE_ONLY)
fly.add_actuators(actuated, actuator_type="position", kp=50, neutral_input=neutral_pose)

fly.colorize()
camera = fly.add_tracking_camera()

# 3. мир и муха в нём
world = FlatGroundWorld()
world.add_fly(
    fly,
    [0, 0, 0.7],                                         # мм над землёй
    Rotation3D(format="quat", values=[1, 0, 0, 0]),      # стоит прямо
    bodysegs_with_ground_contact=ContactBodiesPreset.LEGS_THORAX_ABDOMEN_HEAD,
)

# 4. симуляция
sim = Simulation(world)
name = fly.name
print("имя мухи:", name)
print("всего суставов:", len(fly.get_jointdofs_order()))
print("управляемых:", len(fly.get_actuated_jointdofs_order(ActuatorType.POSITION)))
print("форма углов:", sim.get_joint_angles(name).shape)

try:
    print("Запускаем интерактивный просмотрщик...")

    # 4. Открываем графическое окно MuJoCo
    launch_interactive_viewer(
        sim.mj_model,
        sim.mj_data,
        init_keyframe=None
    )

finally:
    sim.close()
    print("Симуляция завершена.")
