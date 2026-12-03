import numpy as np
import mujoco
from body.fly_model import FlyBody
from nervous_system.motor_pathways import LEGS


class ProprioceptionSensor:
    """Сверхбыстрое чтение углов, скоростей и нагрузок суставов напрямую из mj_data."""

    def __init__(self, body: FlyBody, sim):
        self.body = body
        m = sim.mj_model
        # Индексы qpos и qvel для каждого из 42 актуаторов
        self.qpos_ids = np.array([m.jnt_qposadr[m.actuator_trnid[i, 0]] for i in range(m.nu)], dtype=np.int32)
        self.qvel_ids = np.array([m.jnt_dofadr[m.actuator_trnid[i, 0]] for i in range(m.nu)], dtype=np.int32)

        self.leg_idx = {
            leg: np.array([i for i, d in enumerate(body.actuated_dofs) if leg.lower() in d.lower()], dtype=np.int32)
            for leg in LEGS
        }

        self.tarsus_ids = {}
        for leg in LEGS:
            for b_id in range(m.nbody):
                b_name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b_id) or ""
                if leg.lower() in b_name.lower() and "tarsus" in b_name.lower():
                    self.tarsus_ids[leg] = b_id

    def read(self, sim) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, float]]:
        d = sim.mj_data
        angles = d.qpos[self.qpos_ids] - self.body.neutral_action
        vels = d.qvel[self.qvel_ids]

        leg_angles = {leg: angles[idxs] for leg, idxs in self.leg_idx.items()}
        leg_vels = {leg: vels[idxs] for leg, idxs in self.leg_idx.items()}
        leg_loads = {
            leg: float(np.linalg.norm(d.cfrc_ext[b_id, 3:6])) * 1e5
            for leg, b_id in self.tarsus_ids.items()
        }
        return leg_angles, leg_vels, leg_loads