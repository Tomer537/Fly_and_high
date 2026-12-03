import time
import numpy as np
import mujoco
import torch
from flygym import Simulation
from flygym.anatomy import (
    ActuatedDOFPreset,
    AxisOrder,
    ContactBodiesPreset,
    JointPreset,
    Skeleton,
)
from flygym.compose import ActuatorType, FlatGroundWorld, KinematicPosePreset
from flygym.compose.fly import NeuroMechFly
from flygym.utils.math import Rotation3D


class BANCBrainSimulator:
    """
    Быстрый симулятор спайковой нейросети коннектома BANC v888 (LIF) на GPU/CPU.
    """

    def __init__(
        self,
        brain_path: str = "data/processed/banc_v888_brain.pt",
        dt: float = 1e-4,
        w_scale: float = 0.35,
        device: str | None = None,
    ):
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        print(f"Инициализация мозга BANC v888 на устройстве: {self.device}")

        data = torch.load(brain_path, map_location="cpu", weights_only=False)
        self.num_neurons: int = data["num_neurons"]
        self.motor_groups: dict = data["motor_groups"]
        self.sensory_groups: dict = data["sensory_groups"]
        self.dn_by_type: dict = data["dn_by_type"]

        # Конвертируем COO -> CSR для сверхбыстрого умножения W @ spikes
        W_coo = data["W"].coalesce()
        W_scaled = torch.sparse_coo_tensor(
            W_coo.indices(),
            W_coo.values() * w_scale,
            size=W_coo.shape,
        ).coalesce()
        self.W = W_scaled.to_sparse_csr().to(self.device)

        # Биофизические параметры LIF (калибровка под коннектом дрозофилы)
        self.dt = dt
        self.v_rest = -52.0       # мВ (потенциал покоя)
        self.v_thresh = -45.0     # мВ (порог генерации спайка)
        self.v_reset = -52.0      # мВ (сброс после спайка)
        self.tau_m = 0.020        # 20 мс (постоянная времени мембраны)
        self.tau_syn = 0.005      # 5 мс (постсинаптический ток)
        self.t_refrac = 0.0022    # 2.2 мс (рефрактерный период)

        # Тензоры состояния сети
        self.v = torch.full((self.num_neurons,), self.v_rest, device=self.device)
        self.i_syn = torch.zeros(self.num_neurons, device=self.device)
        self.refrac = torch.zeros(self.num_neurons, device=self.device)
        self.spikes = torch.zeros(self.num_neurons, device=self.device)

        # Предвычисляем тензоры индексов сенсоров и мотонейронов
        self._sensory_tensors = {
            k: torch.tensor(v, dtype=torch.long, device=self.device)
            for k, v in self.sensory_groups.items()
        }
        self._motor_tensors = {
            k: torch.tensor(v, dtype=torch.long, device=self.device)
            for k, v in self.motor_groups.items()
        }

        # Экспоненциальный фильтр мышечной активации для каждой группы мотонейронов
        self.motor_names = sorted(self._motor_tensors.keys())
        self.motor_activation = {k: 0.0 for k in self.motor_names}
        self.tau_muscle = 0.030  # 30 мс инерция мышц

    def encode_proprioception(
        self,
        leg_angles: dict[str, np.ndarray],
        leg_vels: dict[str, np.ndarray],
        leg_loads: dict[str, float],
        dn_drive_types: list[str] | None = None,
        dn_current: float = 30.0,
    ) -> torch.Tensor:
        """
        Формирует вектор входных токов I_ext для всех 157,789 нейронов
        на основе сенсорной обратной связи от тела и нисходящего драйва.
        """
        I_ext = torch.zeros(self.num_neurons, device=self.device)

        # 1. Проприоцепция 6 ног (углы, скорости, нагрузка на лапки)
        for leg in ["LF", "LM", "LH", "RF", "RM", "RH"]:
            ang_key = f"{leg}:angle"
            if ang_key in self._sensory_tensors and len(leg_angles[leg]) > 0:
                idx = self._sensory_tensors[ang_key]
                val = float(np.mean(np.abs(leg_angles[leg]))) * 30.0
                I_ext[idx] += val

            vel_key = f"{leg}:velocity"
            if vel_key in self._sensory_tensors and len(leg_vels[leg]) > 0:
                idx = self._sensory_tensors[vel_key]
                val = float(np.mean(np.abs(leg_vels[leg]))) * 10.0
                I_ext[idx] += val

            str_key = f"{leg}:strain"
            if str_key in self._sensory_tensors:
                idx = self._sensory_tensors[str_key]
                val = float(np.clip(leg_loads.get(leg, 0.0), 0.0, 5.0)) * 20.0
                I_ext[idx] += val

        # 2. Нисходящий драйв из мозга (например, активация DNp09 для запуска ходьбы)
        if dn_drive_types:
            for dn_name in dn_drive_types:
                if dn_name in self.dn_by_type:
                    dn_ids = self.dn_by_type[dn_name]
                    I_ext[dn_ids] += dn_current

        return I_ext

    @torch.no_grad()
    def step(self, I_ext: torch.Tensor) -> None:
        """Один шаг интеграции спайковой сети BANC v888."""
        syn_input = torch.mv(self.W, self.spikes)
        alpha_syn = np.exp(-self.dt / self.tau_syn)
        self.i_syn = alpha_syn * self.i_syn + syn_input

        can_integrate = self.refrac <= 0.0
        self.refrac = torch.clamp(self.refrac - self.dt, min=0.0)

        dv = (-(self.v - self.v_rest) + self.i_syn + I_ext) * (self.dt / self.tau_m)
        self.v = torch.where(can_integrate, self.v + dv, self.v)

        new_spikes = (self.v >= self.v_thresh).float()
        self.v = torch.where(new_spikes > 0, self.v_reset, self.v)
        self.refrac = torch.where(new_spikes > 0, self.t_refrac, self.refrac)
        self.spikes = new_spikes

        alpha_m = np.exp(-self.dt / self.tau_muscle)
        for k, idx in self._motor_tensors.items():
            rate = float(self.spikes[idx].mean().item())
            self.motor_activation[k] = alpha_m * self.motor_activation[k] + (1.0 - alpha_m) * rate


def build_motor_to_dof_mapping(actuated_dofs: list[str]) -> list[tuple[int, list[str], list[str]]]:
    """
    Сопоставляет 42 управляемых сустава NeuroMechFly 2.0 с группами
    мотонейронов антагонистов (разгибатели vs сгибатели) из BANC v888.
    """
    mapping = []
    for dof_idx, dof_name in enumerate(actuated_dofs):
        low = dof_name.lower()
        leg = next((l for l in ["LF", "LM", "LH", "RF", "RM", "RH"] if l.lower() in low), None)
        if not leg:
            continue

        ext_keys, flex_keys = [], []
        if "coxa" in low:
            if "yaw" in low or "pitch" in low:
                ext_keys = [f"{leg}:leg_motor,move_coxa_anterior"]
                flex_keys = [f"{leg}:leg_motor,move_coxa_posterior"]
            else:  # roll
                ext_keys = [f"{leg}:leg_motor,move_coxa_medial"]
                flex_keys = [f"{leg}:leg_motor,move_coxa_posterior_lateral"]
        elif "femur" in low and "pitch" in low:
            ext_keys = [
                f"{leg}:extend_coxa_trochanter_joint,leg_motor",
                f"{leg}:extend_coxa_trochanter_joint,jump_escape",
            ]
            flex_keys = [f"{leg}:flex_coxa_trochanter_joint,leg_motor"]
        elif "tibia" in low:
            ext_keys = [f"{leg}:extend_femur_tibia_joint,leg_motor"]
            flex_keys = [f"{leg}:flex_femur_tibia_joint,leg_motor"]
        elif "tarsus" in low:
            ext_keys = [f"{leg}:extend_tibia_tarsus_joint,leg_motor"]
            flex_keys = [
                f"{leg}:flex_tibia_tarsus_joint,leg_motor",
                f"{leg}:leg_motor,pull_long_tendon",
            ]

        if ext_keys or flex_keys:
            mapping.append((dof_idx, ext_keys, flex_keys))

    return mapping


def main():
    # 1. Инициализация тела NeuroMechFly 2.0
    skeleton = Skeleton(
        joint_preset=JointPreset.ALL_BIOLOGICAL,
        axis_order=AxisOrder.ROLL_PITCH_YAW,
    )
    neutral_pose = KinematicPosePreset.NEUTRAL
    fly = NeuroMechFly()
    fly.add_joints(skeleton, neutral_pose=neutral_pose)

    actuated = skeleton.get_actuated_dofs_from_preset(ActuatedDOFPreset.LEGS_ACTIVE_ONLY)
    fly.add_actuators(actuated, actuator_type="position", kp=45, neutral_input=neutral_pose)
    fly.colorize()

    world = FlatGroundWorld()
    world.add_fly(
        fly,
        [0, 0, 0.85],
        Rotation3D(format="quat", values=[1, 0, 0, 0]),
        bodysegs_with_ground_contact=ContactBodiesPreset.LEGS_THORAX_ABDOMEN_HEAD,
    )
    sim = Simulation(world)
    name = fly.name
    physics_dt = float(sim.mj_model.opt.timestep)

    all_dofs = [str(d) for d in fly.get_jointdofs_order()]
    actuated_dofs = [str(d) for d in fly.get_actuated_jointdofs_order(ActuatorType.POSITION)]
    actuated_idx = np.array([all_dofs.index(d) for d in actuated_dofs], dtype=np.int32)
    neutral_action = sim.get_joint_angles(name)[actuated_idx].copy()

    # Индексы суставов по ногам (регистронезависимый поиск)
    leg_dof_indices = {
        leg: [i for i, d in enumerate(actuated_dofs) if leg.lower() in d.lower()]
        for leg in ["LF", "LM", "LH", "RF", "RM", "RH"]
    }
    # ID тел кончиков лапок для чтения нагрузки (регистронезависимый поиск)
    tarsus_ids = {}
    for leg in ["LF", "LM", "LH", "RF", "RM", "RH"]:
        for b_id in range(sim.mj_model.nbody):
            b_name = mujoco.mj_id2name(sim.mj_model, mujoco.mjtObj.mjOBJ_BODY, b_id)
            if b_name and leg.lower() in b_name.lower() and "tarsus" in b_name.lower():
                tarsus_ids[leg] = b_id

    # 2. Загрузка скомпилированного мозга BANC v888
    brain = BANCBrainSimulator(
        brain_path="data/processed/banc_v888_brain.pt",
        dt=physics_dt,
        w_scale=0.35,
    )
    dof_mapping = build_motor_to_dof_mapping(actuated_dofs)
    print(f"Связано суставов с мотонейронами BANC: {len(dof_mapping)} из {len(actuated_dofs)}")
    print(f"Найдено сенсоров опоры лапок (tarsus): {len(tarsus_ids)} из 6")

    walking_dns = [k for k in brain.dn_by_type.keys() if "DNp09" in k or "pIP9" in k or "MDN" in k]
    print("Найденные управляющие DN в BANC:", walking_dns)

    try:
        # Прогрев физики (муха встаёт на пол)
        sim.set_actuator_inputs(name, ActuatorType.POSITION, neutral_action)
        for _ in range(250):
            sim.step()

        print("\nЗапускаем замкнутый цикл Мозг <-> Тело <-> Среда (2000 шагов)...")
        t0 = time.perf_counter()
        motor_gain = 1.5

        for step in range(2000):
            # --- ФАЗА 1: СЕНСОРИКА (Тело -> Мозг) ---
            angles = sim.get_joint_angles(name)[actuated_idx]
            vels = sim.get_joint_velocities(name)[actuated_idx]

            leg_angles = {leg: angles[idxs] - neutral_action[idxs] for leg, idxs in leg_dof_indices.items()}
            leg_vels = {leg: vels[idxs] for leg, idxs in leg_dof_indices.items()}
            leg_loads = {
                leg: float(np.linalg.norm(sim.mj_data.cfrc_ext[b_id, 3:6])) * 1e5
                for leg, b_id in tarsus_ids.items()
            }

            # После 300-го шага подаём нисходящий сигнал ходьбы (DNp09)
            active_dns = ["DNp09"] if step > 300 else None
            I_ext = brain.encode_proprioception(
                leg_angles, leg_vels, leg_loads,
                dn_drive_types=active_dns,
                dn_current=30.0,
            )

            # --- ФАЗА 2: ИНТЕГРАЦИЯ МОЗГА BANC v888 ---
            brain.step(I_ext)

            # --- ФАЗА 3: МОТОРИКА (Мозг -> Тело) ---
            target_action = neutral_action.copy()
            for dof_idx, ext_keys, flex_keys in dof_mapping:
                ext_act = np.mean([brain.motor_activation.get(k, 0.0) for k in ext_keys]) if ext_keys else 0.0
                flex_act = np.mean([brain.motor_activation.get(k, 0.0) for k in flex_keys]) if flex_keys else 0.0
                target_action[dof_idx] += motor_gain * (ext_act - flex_act)

            # --- ФАЗА 4: ФИЗИКА СРЕДЫ ---
            sim.set_actuator_inputs(name, ActuatorType.POSITION, target_action)
            sim.step()

            if step % 250 == 0:
                total_spikes = int(brain.spikes.sum().item())
                active_mns = sum(1 for v in brain.motor_activation.values() if v > 0.01)
                max_delta = float(np.max(np.abs(target_action - neutral_action)))
                print(
                    f"Шаг {step:04d} | Спайков в мозге: {total_spikes:5d} | "
                    f"Активных групп MN: {active_mns:2d}/71 | Макс. сдвиг сустава: {max_delta:.4f} рад"
                )

        elapsed = time.perf_counter() - t0
        print(f"\nЗамкнутый цикл завершён за {elapsed:.2f} с ({2000/elapsed:.1f} шагов/с).")
    finally:
        sim.close()


if __name__ == "__main__":
    main()