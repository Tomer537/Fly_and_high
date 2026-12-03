import numpy as np
import torch
from brain.neural_simulator import BANCBrainSimulator
from nervous_system.motor_pathways import LEGS


class BodyToBrainEncoder:
    """Преобразует проприоцепцию, сигналы сетчатки и команды DN в токи I_ext для BANC."""

    def __init__(self, brain: BANCBrainSimulator):
        self.brain = brain
        self.cfg = brain.cfg

    def encode(
        self,
        leg_angles: dict[str, np.ndarray],
        leg_vels: dict[str, np.ndarray],
        leg_loads: dict[str, float],
        vision_lr: tuple[float, float] = (0.0, 0.0),
        dn_drive_types: list[str] | None = None,
    ) -> torch.Tensor:
        cfg = self.cfg
        I_ext = (
            torch.randn(self.brain.num_neurons, device=self.brain.device) * cfg.bg_noise_std
            + cfg.bg_noise_mean
        )

        # 1. Проприоцепция 6 ног
        for leg in LEGS:
            ang_key = f"{leg}:angle"
            if ang_key in self.brain.sensory_tensors and len(leg_angles[leg]) > 0:
                I_ext[self.brain.sensory_tensors[ang_key]] += (
                    float(np.mean(np.abs(leg_angles[leg]))) * cfg.gain_angle
                )

            vel_key = f"{leg}:velocity"
            if vel_key in self.brain.sensory_tensors and len(leg_vels[leg]) > 0:
                I_ext[self.brain.sensory_tensors[vel_key]] += (
                    float(np.mean(np.abs(leg_vels[leg]))) * cfg.gain_velocity
                )

            str_key = f"{leg}:strain"
            if str_key in self.brain.sensory_tensors:
                I_ext[self.brain.sensory_tensors[str_key]] += (
                    float(np.clip(leg_loads.get(leg, 0.0), 0.0, 10.0)) * cfg.gain_strain
                )

        # 2. Зрение (левый и правый глаз -> фоторецепторы сетчатки BANC)
        vis_l, vis_r = vision_lr
        if "L:retina" in self.brain.sensory_tensors and vis_l > 0:
            I_ext[self.brain.sensory_tensors["L:retina"]] += vis_l * cfg.gain_vision
        if "R:retina" in self.brain.sensory_tensors and vis_r > 0:
            I_ext[self.brain.sensory_tensors["R:retina"]] += vis_r * cfg.gain_vision

        # 3. Нисходящий драйв ходьбы
        if dn_drive_types:
            for dn_name in dn_drive_types:
                if dn_name in self.brain.dn_by_type:
                    I_ext[self.brain.dn_by_type[dn_name]] += cfg.dn_current

        return I_ext