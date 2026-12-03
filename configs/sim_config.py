from dataclasses import dataclass


@dataclass
class SimConfig:
    brain_path: str = "data/processed/banc_v888_brain.pt"
    device: str | None = None

    # Настройки Real-Time (2000 шагов на 1 сек жизни мухи)
    physics_dt: float = 0.0005
    kp_actuator: float = 22.0
    brain_substeps: int = 1
    sensor_every: int = 8            # опрос зрения/обоняния каждые 4 мс (250 Гц)
    target_fps: float = 30.0         # плавные 30 FPS без тормозов окна
    realtime_cap: bool = True        # не разгоняться быстрее 1.0x RT, если железо тянет быстрее

    w_scale: float = 1.35
    v_rest: float = -52.0
    v_thresh: float = -45.0
    v_reset: float = -52.0
    tau_m: float = 0.020
    tau_syn: float = 0.005
    t_refrac: float = 0.0020
    tau_muscle: float = 0.022

    tau_adapt: float = 0.055
    b_adapt: float = 8.0

    # Откалибровано под dt = 0.0005 с (чтобы не было всплеска спайков и прыжков)
    bg_noise_std: float = 1.8
    bg_noise_mean: float = 1.6
    gain_angle: float = 75.0
    gain_velocity: float = 25.0
    gain_strain: float = 20.0
    gain_vision: float = 160.0
    gain_olfaction: float = 180.0

    dn_prefixes: tuple[str, ...] = ("DNp09", "pIP9", "DNg02", "DNb01", "P9")
    steering_dns: tuple[str, ...] = ("DNa01", "DNa02", "DNb02")
    dn_current_max: float = 220.0

    motor_gain: float = 1.8
    cpg_stride_amp: float = 0.25
    cpg_lift_amp: float = 0.46
    steering_gain: float = 14.0
    max_delta_rad: float = 0.62
    warmup_steps: int = 80