import numpy as np
import mujoco
from body.fly_model import FlyBody
from nervous_system.motor_pathways import LEGS


class ProprioceptionSensor:
    """Считывает углы, скорости суставов и контактные силы опоры лапок из MuJoCo."""

    def __init__(self, body: FlyBody):
        self.body = body

    def read(self, sim) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, float]]:
        mujoco.mj_rnePostConstraint(sim.mj_model, sim.mj_data)
        angles = sim.get_joint_angles(self.body.name)[self.body.actuated_idx]
        vels = sim.get_joint_velocities(self.body.name)[self.body.actuated_idx]

        leg_angles = {
            leg: angles[idxs] - self.body.neutral_action[idxs]
            for leg, idxs in self.body.leg_dof_indices.items()
        }
        leg_vels = {
            leg: vels[idxs]
            for leg, idxs in self.body.leg_dof_indices.items()
        }
        leg_loads = {
            leg: float(np.linalg.norm(sim.mj_data.cfrc_ext[b_id, 3:6])) * 1e6
            for leg, b_id in self.body.tarsus_ids.items()
        }
        return leg_angles, leg_vels, leg_loads