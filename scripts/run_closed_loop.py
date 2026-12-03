import time
import numpy as np
import mujoco
import mujoco.viewer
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
    Симулятор спайковой нейросети коннектома BANC v888 (LIF) на GPU/CPU.
    """

    def __init__(
        self,
        brain_path: str = "data/processed/banc_v888_brain.pt",
        dt: float = 1e-4,
        w_scale: float = 1.25,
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

        W_coo = data["W"].coalesce()
        W_scaled = torch.sparse_coo_tensor(
            W_coo.indices(),
            W_coo.values() * w_scale,
            size=W_coo.shape,
        ).coalesce()
        self.W = W_scaled.to_sparse_csr().to(self.device)

        self.dt = dt
        self.v_rest = -52.0
        self.v_thresh = -45.0
        self.v_reset = -52.0
        self.tau_m = 0.020
        self.tau_syn = 0.005
        self.t_refrac = 0.0020

        self.v = torch.full((self.num_neurons,), self.v_rest, device=self.device)
        self.i_syn = torch.zeros(self.num_neurons, device=self.device)
        self.refrac = torch.zeros(self.num_neurons, device=self.device)
        self.spikes = torch.zeros(self.num_neurons, device=self.device)

        self._sensory_tensors = {
            k: torch.tensor(v, dtype=torch.long, device=self.device)
            for k, v in self.sensory_groups.items()
        }
        self._motor_tensors = {
            k: torch.tensor(v, dtype=torch.long, device=self.device)
            for k, v in self.motor_groups.items()
        }

        self.motor_names = sorted(self._motor_tensors.keys())
        self.motor_activation = {k: 0.0 for k in self.motor_names}
        self.tau_muscle = 0.030

    def encode_proprioception(
        self,
        leg_angles: dict[str, np.ndarray],
        leg_vels: dict[str, np.ndarray],
        leg_loads: dict[str, float],
        dn_drive_types: list[str] | None = None,
        dn_current: float = 320.0,
    ) -> torch.Tensor:
        I_ext = torch.randn(self.num_neurons, device=self.device) * 4.5 + 3.2

        for leg in ["LF", "LM", "LH", "RF", "RM", "RH"]:
            ang_key = f"{leg}:angle"
            if ang_key in self._sensory_tensors and len(leg_angles[leg]) > 0:
                idx = self._sensory_tensors[ang_key]
                I_ext[idx] += float(np.mean(np.abs(leg_angles[leg]))) * 140.0

            vel_key = f"{leg}:velocity"
            if vel_key in self._sensory_tensors and len(leg_vels[leg]) > 0:
                idx = self._sensory_tensors[vel_key]
                I_ext[idx] += float(np.mean(np.abs(leg_vels[leg]))) * 50.0

            str_key = f"{leg}:strain"
            if str_key in self._sensory_tensors:
                idx = self._sensory_tensors[str_key]
                I_ext[idx] += float(np.clip(leg_loads.get(leg, 0.0), 0.0, 10.0)) * 40.0

        if dn_drive_types:
            for dn_name in dn_drive_types:
                if dn_name in self.dn_by_type:
                    I_ext[self.dn_by_type[dn_name]] += dn_current

        return I_ext

    @torch.no_grad()
    def step(self, I_ext: torch.Tensor) -> None:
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
            else:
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
    # 1. Тело и мир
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

    # Уменьшаем силу захвата мышкой в окне MuJoCo под масштаб 1-мг мухи
    sim.mj_model.vis.map.force = 1e-8

    all_dofs = [str(d) for d in fly.get_jointdofs_order()]
    actuated_dofs = [str(d) for d in fly.get_actuated_jointdofs_order(ActuatorType.POSITION)]
    actuated_idx = np.array([all_dofs.index(d) for d in actuated_dofs], dtype=np.int32)
    neutral_action = sim.get_joint_angles(name)[actuated_idx].copy()

    leg_dof_indices = {
        leg: [i for i, d in enumerate(actuated_dofs) if leg.lower() in d.lower()]
        for leg in ["LF", "LM", "LH", "RF", "RM", "RH"]
    }
    tarsus_ids = {}
    thorax_id = 1
    for b_id in range(sim.mj_model.nbody):
        b_name = mujoco.mj_id2name(sim.mj_model, mujoco.mjtObj.mjOBJ_BODY, b_id)
        if not b_name:
            continue
        if "thorax" in b_name.lower():
            thorax_id = b_id
        for leg in ["LF", "LM", "LH", "RF", "RM", "RH"]:
            if leg.lower() in b_name.lower() and "tarsus" in b_name.lower():
                tarsus_ids[leg] = b_id

    # 2. Загрузка мозга BANC v888
    brain = BANCBrainSimulator(
        brain_path="data/processed/banc_v888_brain.pt",
        dt=physics_dt,
        w_scale=1.25,
    )
    dof_mapping = build_motor_to_dof_mapping(actuated_dofs)

    # Собираем все доступные нисходящие нейроны ходьбы из BANC
    target_dn_prefixes = ("DNp09", "pIP9", "DNg02", "DNb01", "P9")
    walking_dns = [k for k in brain.dn_by_type.keys() if k.startswith(target_dn_prefixes)]
    print("Активный пул нисходящих нейронов ходьбы:", walking_dns)

    try:
        # Прогрев физики до касания пола
        sim.set_actuator_inputs(name, ActuatorType.POSITION, neutral_action)
        for _ in range(250):
            sim.step()

        print("\nОткрываем окно симуляции! Для выхода просто закрой окно MuJoCo.")
        motor_gain = 6.5
        max_delta_rad = 0.55
        render_every = 15  # обновляем картинку каждые 15 шагов физики (~60 FPS на экране)

        with mujoco.viewer.launch_passive(sim.mj_model, sim.mj_data) as viewer:
            # Наводим камеру крупным планом на муху
            viewer.cam.lookat[:] = sim.mj_data.xpos[thorax_id]
            viewer.cam.distance = 6.0
            viewer.cam.elevation = -25.0
            viewer.cam.azimuth = 135.0

            step = 0
            while viewer.is_running():
                frame_start = time.perf_counter()

                # 1. Сенсорика (Тело -> Мозг)
                mujoco.mj_rnePostConstraint(sim.mj_model, sim.mj_data)
                angles = sim.get_joint_angles(name)[actuated_idx]
                vels = sim.get_joint_velocities(name)[actuated_idx]

                leg_angles = {leg: angles[idxs] - neutral_action[idxs] for leg, idxs in leg_dof_indices.items()}
                leg_vels = {leg: vels[idxs] for leg, idxs in leg_dof_indices.items()}
                leg_loads = {
                    leg: float(np.linalg.norm(sim.mj_data.cfrc_ext[b_id, 3:6])) * 1e6
                    for leg, b_id in tarsus_ids.items()
                }

                # После первых 200 шагов подаём тонический сигнал ходьбы в мозг
                active_dns = walking_dns if step > 200 else None
                I_ext = brain.encode_proprioception(
                    leg_angles, leg_vels, leg_loads,
                    dn_drive_types=active_dns,
                    dn_current=320.0,
                )

                # 2. Шаг мозга BANC v888
                for _ in range(2):
                    brain.step(I_ext)

                # 3. Моторика (Мозг -> Тело)
                deltas = np.zeros_like(neutral_action)
                for dof_idx, ext_keys, flex_keys in dof_mapping:
                    ext_act = np.mean([brain.motor_activation.get(k, 0.0) for k in ext_keys]) if ext_keys else 0.0
                    flex_act = np.mean([brain.motor_activation.get(k, 0.0) for k in flex_keys]) if flex_keys else 0.0
                    deltas[dof_idx] = motor_gain * (ext_act - flex_act)

                deltas = np.clip(deltas, -max_delta_rad, max_delta_rad)
                target_action = neutral_action + deltas

                # 4. Физика
                sim.set_actuator_inputs(name, ActuatorType.POSITION, target_action)
                sim.step()

                # 5. Синхронизация окна и камеры
                if step % render_every == 0:
                    viewer.cam.lookat[:] = sim.mj_data.xpos[thorax_id]
                    viewer.sync()

                if step % 500 == 0:
                    total_spikes = int(brain.spikes.sum().item())
                    pos = sim.mj_data.xpos[thorax_id]
                    print(
                        f"Шаг {step:05d} | Спайков: {total_spikes:4d} | "
                        f"Макс. сдвиг: {np.max(np.abs(deltas)):.3f} рад | "
                        f"Позиция: [{pos[0]:+.2f}, {pos[1]:+.2f}, {pos[2]:+.2f}]"
                    )

                step += 1

    finally:
        sim.close()
        print("Окно закрыто, симуляция завершена.")


if __name__ == "__main__":
    main()