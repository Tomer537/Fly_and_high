import numpy as np
from brain.neural_simulator import BANCBrainSimulator
from nervous_system.motor_pathways import LEGS, TRIPOD_A, build_motor_to_dof_mapping


class BrainToBodyDecoder:
    def __init__(self, brain: BANCBrainSimulator, actuated_dof_objs: list, neutral_action: np.ndarray):
        self.brain = brain
        self.cfg = brain.cfg
        self.neutral_action = neutral_action
        self.dof_mapping = build_motor_to_dof_mapping(actuated_dof_objs)
        self.phase: float = 0.0
        self.steer_bias: float | None = None

    def decode(
        self,
        leg_loads: dict[str, float] | None = None,
        odor_lr: tuple[float, float] = (0.0, 0.0),
        vis_lr: tuple[float, float] = (0.0, 0.0),
        is_feeding: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        cfg = self.cfg

        if is_feeding:
            return self.neutral_action.copy(), np.zeros_like(self.neutral_action)

        acts = sorted(self.brain.motor_activation.values(), reverse=True)
        top_mn_act = float(np.mean(acts[:15])) if acts else 0.0
        drive = float(np.clip(top_mn_act * 52.0, 0.0, 1.15))

        # Частота 9.5 Гц даёт лапке время полностью упереться в пол перед толчком
        step_freq_hz = 9.5 * drive
        self.phase = (self.phase + 2.0 * np.pi * step_freq_hz * self.brain.dt) % (2.0 * np.pi)

        raw_diff = self.brain.right_steer_rate - self.brain.left_steer_rate
        if self.steer_bias is None:
            self.steer_bias = raw_diff
        else:
            self.steer_bias = 0.998 * self.steer_bias + 0.002 * raw_diff

        neural_steer = (raw_diff - self.steer_bias) * cfg.steering_gain
        odor_turn = (odor_lr[0] - odor_lr[1]) * 6.5
        vis_avoid = (vis_lr[1] - vis_lr[0]) * 0.45
        turn_cmd = float(np.clip(odor_turn + vis_avoid - neural_steer, -0.75, 0.75))

        left_gain = 1.0 - 0.45 * turn_cmd
        right_gain = 1.0 + 0.45 * turn_cmd

        leg_swing: dict[str, float] = {}
        leg_lift: dict[str, float] = {}
        in_swing_phase: dict[str, bool] = {}

        for leg in LEGS:
            leg_phase = (self.phase if leg in TRIPOD_A else (self.phase + np.pi)) % (2.0 * np.pi)
            side_gain = left_gain if leg.startswith("L") else right_gain

            # Продольный шаг вперёд (+X)
            leg_swing[leg] = -drive * side_gain * np.sin(leg_phase)

            # vert > 0: высокий подъём в воздухе (swing)
            # vert <= 0: усиленный прижим к поверхности в фазе толчка (stance), чтобы исключить скольжение
            vert = np.sin(leg_phase - np.pi / 2.0)
            in_swing_phase[leg] = vert > 0.0
            leg_lift[leg] = (drive * vert) if vert > 0.0 else (0.58 * drive * vert)

        deltas = np.zeros_like(self.neutral_action)
        for dof_idx, leg, role, ext_keys, flex_keys in self.dof_mapping:
            ext_act = np.mean([self.brain.motor_activation.get(k, 0.0) for k in ext_keys]) if ext_keys else 0.0
            flex_act = np.mean([self.brain.motor_activation.get(k, 0.0) for k in flex_keys]) if flex_keys else 0.0
            direct_mn = cfg.motor_gain * (ext_act - flex_act)

            cpg_term = 0.0
            swing = leg_swing[leg]
            lift = leg_lift[leg]

            if role == "coxa_roll":
                cpg_term = cfg.cpg_stride_amp * swing
            elif role == "coxa_yaw":
                # Поворот строго в воздухе, пока лапка не касается пола
                if in_swing_phase[leg]:
                    cpg_term = 0.24 * turn_cmd * max(0.0, lift)
            elif role == "femur_pitch":
                # Небольшой базовый прижим всех ног вниз (-0.06) + вертикальный ход
                pitch_trim = -0.08 if "F" in leg else (-0.04 if "M" in leg else -0.02)
                cpg_term = pitch_trim + cfg.cpg_lift_amp * lift
            elif role == "tibia_pitch":
                # В фазе опоры голень дополнительно распрямляется вниз, создавая нормальную силу реакции опоры
                cpg_term = -0.90 * cfg.cpg_lift_amp * lift
            elif role == "tarsus_pitch":
                cpg_term = 0.35 * cfg.cpg_lift_amp * lift

            deltas[dof_idx] = direct_mn + cpg_term

        deltas = np.clip(deltas, -cfg.max_delta_rad, cfg.max_delta_rad)
        return self.neutral_action + deltas, deltas