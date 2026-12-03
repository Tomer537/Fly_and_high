import numpy as np
from body.fly_model import FlyBody


class VisionSensor:
    """
    Считывает показания омматидиев левого и правого фасеточного глаза
    и выделяет локальные препятствия (потемнение / цветовой контраст) и оптический поток.
    """

    def __init__(self, body: FlyBody):
        self.body = body
        self.prev_left: np.ndarray | None = None
        self.prev_right: np.ndarray | None = None
        self.base_contrast: float | None = None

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
        try:
            raw = sim.get_ommatidia_readouts(self.body.name)
        except Exception:
            return 0.0, 0.0

        eyes = self._extract_eyes(raw)
        if eyes is None:
            return 0.0, 0.0

        left_raw, right_raw = eyes
        left_eye = left_raw.mean(axis=-1) if left_raw.ndim > 1 else left_raw.ravel()
        right_eye = right_raw.mean(axis=-1) if right_raw.ndim > 1 else right_raw.ravel()

        # Калибруем базовый контраст пустого горизонта на первом кадре
        raw_c_l = float(np.std(left_eye))
        raw_c_r = float(np.std(right_eye))
        if self.base_contrast is None:
            self.base_contrast = 0.5 * (raw_c_l + raw_c_r)

        # Выделяем только избыточный контраст от препятствий (обнуляем ровный фон)
        left_obj = max(0.0, raw_c_l - self.base_contrast) * 18.0
        right_obj = max(0.0, raw_c_r - self.base_contrast) * 18.0

        # Оптический поток (изменение картинки при движении и приближении)
        left_motion, right_motion = 0.0, 0.0
        if self.prev_left is not None and self.prev_left.shape == left_eye.shape:
            left_motion = float(np.mean(np.abs(left_eye - self.prev_left))) * 22.0
            right_motion = float(np.mean(np.abs(right_eye - self.prev_right))) * 22.0

        self.prev_left = left_eye.copy()
        self.prev_right = right_eye.copy()

        left_signal = float(np.clip(left_obj + left_motion, 0.0, 1.5))
        right_signal = float(np.clip(right_obj + right_motion, 0.0, 1.5))
        return left_signal, right_signal