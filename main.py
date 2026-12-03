
import numpy as np
import mujoco
import mujoco.viewer

from configs.sim_config import SimConfig
from body.fly_model import FlyBody
from environment.world import FlyWorld
from brain.neural_simulator import BANCBrainSimulator
from sensors.proprioception import ProprioceptionSensor
from sensors.vision import VisionSensor
from integration.body_to_brain import BodyToBrainEncoder
from integration.brain_to_body import BrainToBodyDecoder


def main():
    cfg = SimConfig()

    # 1. Инициализация тела и окружения
    body = FlyBody(kp=cfg.kp_actuator)
    env = FlyWorld(body)

    # 2. Инициализация мозга BANC
    brain = BANCBrainSimulator(cfg, dt=env.dt)

    # 3. Инициализация сенсоров и интеграции
    proprio = ProprioceptionSensor(body)
    vision = VisionSensor(body)

    encoder = BodyToBrainEncoder(brain)
    decoder = BrainToBodyDecoder(
        brain,
        body.actuated_dof_objs,
        body.neutral_action
    )

    walking_dns = [
        k for k in brain.dn_by_type.keys()
        if k.startswith(cfg.dn_prefixes)
    ]

    print(
        f"[System] Суставы: {len(decoder.dof_mapping)}/42 | "
        f"Фоторецепторы: "
        f"L={len(brain.sensory_groups.get('L:retina', []))}, "
        f"R={len(brain.sensory_groups.get('R:retina', []))}"
    )

    try:
        # 4. Подготовка физического окружения
        env.warmup(cfg.warmup_steps)

        print("[System] Запуск интерактивного окна MuJoCo со зрением...")

        with mujoco.viewer.launch_passive(
            env.sim.mj_model,
            env.sim.mj_data
        ) as viewer:

            # Настройка камеры
            with viewer.lock():
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                viewer.cam.trackbodyid = body.thorax_id

                viewer.cam.distance = 8.0
                viewer.cam.elevation = -30.0
                viewer.cam.azimuth = 145.0

            step = 0
            vis_lr = (0.0, 0.0)

            # 5. Главный цикл: тело -> мозг -> тело
            while viewer.is_running():

                # А. Проприоцепция и зрение
                leg_angles, leg_vels, leg_loads = proprio.read(env.sim)

                if step % cfg.vision_every == 0:
                    vis_lr = vision.read(env.sim)

                # Б. Сенсорные сигналы для BANC
                active_dns = (
                    walking_dns
                    if step > cfg.dn_start_step
                    else None
                )

                I_ext = encoder.encode(
                    leg_angles,
                    leg_vels,
                    leg_loads,
                    vision_lr=vis_lr,
                    dn_drive_types=active_dns,
                )

                # В. Шаг нейронной сети
                for _ in range(cfg.brain_substeps):
                    brain.step(I_ext)

                # Г. Преобразование активности мозга в движения
                target_action, deltas = decoder.decode(
                    leg_loads=leg_loads
                )

                # Д. Шаг физической симуляции
                env.step(target_action)

                # Е. Передача актуального состояния в Viewer
                viewer.sync(state_only=True)

                # Ж. Диагностическая информация
                if step % 500 == 0:
                    pos = env.sim.mj_data.xpos[body.thorax_id]

                    print(
                        f"Шаг {step:05d} | "
                        f"Спайков: {int(brain.spikes.sum().item()):4d} | "
                        f"Глаза L/R: {vis_lr[0]:.2f}/{vis_lr[1]:.2f} | "
                        f"DNa L/R: "
                        f"{brain.left_steer_rate:.3f}/"
                        f"{brain.right_steer_rate:.3f} | "
                        f"Позиция: "
                        f"[{pos[0]:+.2f}, "
                        f"{pos[1]:+.2f}, "
                        f"{pos[2]:+.2f}]"
                    )

                step += 1

    finally:
        env.close()
        print("[System] Симуляция завершена.")


if __name__ == "__main__":
    main()
