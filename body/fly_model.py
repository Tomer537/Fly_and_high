import numpy as np
import mujoco
from flygym.anatomy import ActuatedDOFPreset, AxisOrder, JointPreset, Skeleton
from flygym.compose import ActuatorType, KinematicPosePreset
from flygym.compose.fly import NeuroMechFly
from nervous_system.motor_pathways import LEGS


def extract_leg_from_dof(dof_obj) -> str | None:
    """Извлекает код ноги (LF, LM, LH, RF, RM, RH) строго по префиксу сегмента child."""
    child_name = getattr(getattr(dof_obj, "child", None), "name", str(dof_obj)).lower()
    for leg in LEGS:
        if child_name.startswith(f"{leg.lower()}_"):
            return leg
    return None


class FlyBody:
    """Обёртка над моделью NeuroMechFly 2.0 и её индексными картами в MuJoCo."""

    def __init__(self, kp: float = 65.0):
        self.skeleton = Skeleton(
            joint_preset=JointPreset.ALL_BIOLOGICAL,
            axis_order=AxisOrder.ROLL_PITCH_YAW,
        )
        self.neutral_pose = KinematicPosePreset.NEUTRAL
        self.fly = NeuroMechFly()
        self.fly.add_joints(self.skeleton, neutral_pose=self.neutral_pose)

        actuated = self.skeleton.get_actuated_dofs_from_preset(ActuatedDOFPreset.LEGS_ACTIVE_ONLY)
        self.fly.add_actuators(actuated, actuator_type="position", kp=kp, neutral_input=self.neutral_pose)
        self.fly.add_vision()
        #self.fly.colorize()
        self.fly.colorize()

        self.name = self.fly.name
        self.actuated_idx: np.ndarray | None = None
        self.actuated_dof_objs: list = []
        self.actuated_dofs: list[str] = []
        self.neutral_action: np.ndarray | None = None
        self.leg_dof_indices: dict[str, list[int]] = {}
        self.tarsus_ids: dict[str, int] = {}
        self.thorax_id: int = 1

    def bind_simulation(self, sim) -> None:
        all_dofs = [str(d) for d in self.fly.get_jointdofs_order()]
        self.actuated_dof_objs = list(self.fly.get_actuated_jointdofs_order(ActuatorType.POSITION))
        self.actuated_dofs = [str(d) for d in self.actuated_dof_objs]
        self.actuated_idx = np.array([all_dofs.index(d) for d in self.actuated_dofs], dtype=np.int32)
        self.neutral_action = sim.get_joint_angles(self.name)[self.actuated_idx].copy()

        self.leg_dof_indices = {
            leg: [i for i, d in enumerate(self.actuated_dof_objs) if extract_leg_from_dof(d) == leg]
            for leg in LEGS
        }

        for b_id in range(sim.mj_model.nbody):
            b_name = mujoco.mj_id2name(sim.mj_model, mujoco.mjtObj.mjOBJ_BODY, b_id)
            if not b_name:
                continue
            low = b_name.lower()
            if "thorax" in low:
                self.thorax_id = b_id
            for leg in LEGS:
                if f"{leg.lower()}_tarsus" in low:
                    self.tarsus_ids[leg] = b_id