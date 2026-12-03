import numpy as np
import mujoco
from body.fly_model import FlyBody


class OlfactionSensor:
    """
    Моделирует левую и правую антенны дрозофилы: вычисляет концентрацию запаха
    от источников пищи с учётом позиции и ориентации головы в MuJoCo.
    """

    def __init__(self, body: FlyBody):
        self.body = body

    def read(self, sim, food_sources: list[dict]) -> tuple[float, float, float]:
        """
        Возвращает (left_odor, right_odor, max_concentration) для возбуждения
        L:olfactory / R:olfactory в BANC v888.
        """
        pos = sim.mj_data.xpos[self.body.thorax_id]
        xmat = sim.mj_data.xmat[self.body.thorax_id].reshape(3, 3)

        # Локальные оси мухи: forward (+X), left (+Y)
        forward = xmat[:, 0][:2]
        left_vec = xmat[:, 1][:2]
        norm_f = np.linalg.norm(forward)
        norm_l = np.linalg.norm(left_vec)
        if norm_f > 1e-6:
            forward = forward / norm_f
        if norm_l > 1e-6:
            left_vec = left_vec / norm_l

        # Виртуальные точки левой и правой антенн впереди головы (смещение 1.4 мм вперёд и +-0.35 мм вбок)
        head_xy = pos[:2] + 1.4 * forward
        ant_l = head_xy + 0.35 * left_vec
        ant_r = head_xy - 0.35 * left_vec

        odor_l, odor_r, center_conc = 0.0, 0.0, 0.0
        for food in food_sources:
            if food["amount"] <= 0.05:
                continue
            f_xy = np.asarray(food["pos"][:2], dtype=np.float32)
            radius = food["radius"]
            strength = food["amount"]

            d_l = float(np.linalg.norm(ant_l - f_xy))
            d_r = float(np.linalg.norm(ant_r - f_xy))
            d_c = float(np.linalg.norm(head_xy - f_xy))

            # Гауссов шлейф запаха
            odor_l += strength * np.exp(-(d_l ** 2) / (2.0 * radius ** 2))
            odor_r += strength * np.exp(-(d_r ** 2) / (2.0 * radius ** 2))
            center_conc = max(center_conc, strength * np.exp(-(d_c ** 2) / (2.0 * radius ** 2)))

        return float(np.clip(odor_l, 0.0, 1.5)), float(np.clip(odor_r, 0.0, 1.5)), float(center_conc)