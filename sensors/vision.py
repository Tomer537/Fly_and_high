import numpy as np
from body.fly_model import FlyBody


class VisionSensor:
    """
    Считывает показания омматидиев левого и правого фасеточного глаза
    через sim.get_ommatidia_readouts() и вычисляет контраст + оптический поток.
    """

    def __init__(self, body: FlyBody):
        self.body = body
        self.prev_left: np.ndarray | None = None
        self.prev_right: np.ndarray | None = None

    def _extract_eyes(self, raw) -> tuple[np.ndarray, np.ndarray] | None:
        if raw is None:
            return None
        if isinstance(raw, dict):
            l_val = raw.get("left", raw.get("L", None))
            r_val = raw.get("right", raw.get("R", None))
            if l_val is not None and r_val is not None:
                return np.asarray(l_val, dtype=np.float32), np.asarray(r_val, dtype=np.float32)
        if isinstance(raw, (tuple, list)) and len(raw) >= 2:
            return np.asarray(raw[0], dtype=np.float32), np.asarray(raw[1], dtype=np.float32)

        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim >= 2 and arr.shape[0] >= 2:
            return arr[0], arr[1]
        return None

    def read(self, sim) -> tuple[float, float]:
        """
        Возвращает (left_signal, right_signal) — зрительное возбуждение
        для левых и правых фоторецепторов BANC v888 (L:retina / R:retina).
        """
        try:
            raw = sim.get_ommatidia_readouts(self.body.name)
        except Exception:
            return 0.0, 0.0

        eyes = self._extract_eyes(raw)
        if eyes is None:
            return 0.0, 0.0

        left_raw, right_raw = eyes
        # Усредняем по цветовым каналам (R, G, B), если последняя ось > 1
        left_eye = left_raw.mean(axis=-1) if left_raw.ndim > 1 else left_raw.ravel()
        right_eye = right_raw.mean(axis=-1) if right_raw.ndim > 1 else right_raw.ravel()

        # Пространственный контраст (реакция на тёмные/цветные столбы в поле зрения)
        left_contrast = float(np.std(left_eye)) * 4.0
        right_contrast = float(np.std(right_eye)) * 4.0

        # Временной оптический поток (изменение яркости омматидиев при движении)
        left_motion, right_motion = 0.0, 0.0
        if self.prev_left is not None and self.prev_left.shape == left_eye.shape:
            left_motion = float(np.mean(np.abs(left_eye - self.prev_left))) * 15.0
            right_motion = float(np.mean(np.abs(right_eye - self.prev_right))) * 15.0

        self.prev_left = left_eye.copy()
        self.prev_right = right_eye.copy()

        left_signal = float(np.clip(left_contrast + left_motion, 0.0, 1.5))
        right_signal = float(np.clip(right_contrast + right_motion, 0.0, 1.5))
        return left_signal, right_signal