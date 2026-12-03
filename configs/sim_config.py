from dataclasses import dataclass


@dataclass
class SimConfig:
    # Пути
    brain_path: str = "data/processed/banc_v888_brain.pt"
    device: str | None = None

    # Биофизика нейросети LIF + спайковая адаптация (SFA)
    w_scale: float = 1.35
    v_rest: float = -52.0
    v_thresh: float = -45.0
    v_reset: float = -52.0
    tau_m: float = 0.020
    tau_syn: float = 0.005
    t_refrac: float = 0.0020
    tau_muscle: float = 0.022
    brain_substeps: int = 2

    # Медленный ток адаптации (ритмогенез VNC)
    tau_adapt: float = 0.055
    b_adapt: float = 8.0

    # Фоновый шум и сенсорные коэффициенты
    bg_noise_std: float = 3.5
    bg_noise_mean: float = 3.2
    gain_angle: float = 150.0
    gain_velocity: float = 55.0
    gain_strain: float = 45.0
    gain_vision: float = 220.0      # чувствительность фоторецепторов сетчатки (L:retina / R:retina)

    # Нисходящее управление (локомоция и руление)
    dn_prefixes: tuple[str, ...] = ("DNp09", "pIP9", "DNg02", "DNb01", "P9")
    steering_dns: tuple[str, ...] = ("DNa01", "DNa02", "DNb02")
    dn_current: float = 380.0
    dn_start_step: int = 150

    # Моторика и физика быстрой триподальной походки
    kp_actuator: float = 70.0
    motor_gain: float = 2.5
    cpg_stride_amp: float = 0.48
    cpg_lift_amp: float = 0.52
    steering_gain: float = 14.0     # чувствительность поворота от спайков DNa01/DNa02
    max_delta_rad: float = 0.72
    warmup_steps: int = 200
    render_every: int = 15