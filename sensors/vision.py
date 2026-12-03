import numpy as np
from body.fly_model import FlyBody


class VisionSensor:
    """
    Быстрый сенсор фасеточных глаз: проецирует препятствия в поле зрения левого
    и правого глаза с учётом курса мухи (без тормозов OpenGL-рендера омматидиев).
    """

    def __init__(self, body: FlyBody):
        self.body = body

    def read(self, sim, obstacles: list[tuple[float, float, float]]) -> tuple[float, float]:
        pos = sim.mj_data.xpos[self.body.thorax_id]
        xmat = sim.mj_data.xmat[self.body.thorax_id].reshape(3, 3)

        forward = xmat[:, 0][:2]
        left_vec = xmat[:, 1][:2]
        nf, nl = np.linalg.norm(forward), np.linalg.norm(left_vec)
        if nf > 1e-6:
            forward = forward / nf
        if nl > 1e-6:
            left_vec = left_vec / nl

        vis_l, vis_r = 0.0, 0.0
        for ox, oy, rad in obstacles:
            rel = np.array([ox - pos[0], oy - pos[1]], dtype=np.float32)
            dist = float(np.linalg.norm(rel))
            if dist < 0.2 or dist > 9.0:
                continue

            dir_vec = rel / dist
            fwd_proj = float(np.dot(dir_vec, forward))
            if fwd_proj < -0.1:  # объект позади мухи
                continue

            side_proj = float(np.dot(dir_vec, left_vec))  # >0 слева, <0 справа
            looming = float(np.clip((rad + 0.8) / max(dist, 0.6), 0.0, 1.5))

            if side_proj >= 0:
                vis_l += looming * (0.4 + 0.6 * side_proj)
            else:
                vis_r += looming * (0.4 + 0.6 * (-side_proj))

        return float(np.clip(vis_l, 0.0, 1.5)), float(np.clip(vis_r, 0.0, 1.5))