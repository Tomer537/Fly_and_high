import numpy as np
from body.fly_model import FlyBody


class OlfactionSensor:
    """Вычисляет концентрацию запаха и направленный градиент между левой и правой антенной."""

    def __init__(self, body: FlyBody):
        self.body = body

    def read(self, sim, food_sources: list[dict]) -> tuple[float, float, float]:
        pos = sim.mj_data.xpos[self.body.thorax_id]
        xmat = sim.mj_data.xmat[self.body.thorax_id].reshape(3, 3)

        forward = xmat[:, 0][:2]
        left_vec = xmat[:, 1][:2]
        nf, nl = np.linalg.norm(forward), np.linalg.norm(left_vec)
        if nf > 1e-6:
            forward = forward / nf
        if nl > 1e-6:
            left_vec = left_vec / nl

        head_xy = pos[:2] + 1.4 * forward
        ant_l = head_xy + 0.85 * left_vec
        ant_r = head_xy - 0.85 * left_vec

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

            c_l = strength / (1.0 + (d_l / radius) ** 2)
            c_r = strength / (1.0 + (d_r / radius) ** 2)
            c_c = strength / (1.0 + (d_c / radius) ** 2)

            if c_c > center_conc:
                center_conc = c_c
                odor_l = c_l
                odor_r = c_r

        return float(odor_l), float(odor_r), float(center_conc)