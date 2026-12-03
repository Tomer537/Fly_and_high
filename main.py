import numpy as np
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

    body = FlyBody(kp=cfg.kp_actuator)
    env = FlyWorld(body)

    brain = BANCBrainSimulator(cfg, dt=env.dt)
    proprio = ProprioceptionSensor(body)
    vision = VisionSensor(body)
    encoder = BodyToBrainEncoder(brain)
    decoder = BrainToBodyDecoder(brain, body.actuated_dof_objs, body.neutral_action)

    walking_dns = [k for k in brain.dn_by_type.keys() if k.startswith(cfg.dn_prefixes)]
    print(f"[System] Суставы: {len(decoder.dof_mapping)}/42 | Фоторецепторы: L={len(brain.sensory_groups.get('L:retina', []))}, R={len(brain.sensory_groups.get('R:retina', []))}")

    try:
        env.warmup(cfg.warmup_steps)
        print("[System] Запуск интерактивного окна MuJoCo со зрением...")

        with mujoco.viewer.launch_passive(env.sim.mj_model, env.sim.mj_data) as viewer:
            viewer.cam.lookat[:] = env.sim.mj_data.xpos[body.thorax_id]
            viewer.cam.distance = 8.0
            viewer.cam.elevation = -30.0
            viewer.cam.azimuth = 145.0

            step = 0
            vis_lr = (0.0, 0.0)
            while viewer.is_running():
                # 1. Считываем проприоцепцию и (каждые 5 шагов для скорости) зрение глаз
                leg_angles, leg_vels, leg_loads = proprio.read(env.sim)
                if step % 5 == 0:
                    vis_lr = vision.read(env.sim)

                active_dns = walking_dns if step > cfg.dn_start_step else None
                I_ext = encoder.encode(
                    leg_angles,
                    leg_vels,
                    leg_loads,
                    vision_lr=vis_lr,
                    dn_drive_types=active_dns,
                )

                # 2. Шаг мозга BANC v888 (зрение -> зрительная доля -> DN -> VNC -> мотонейроны)
                for _ in range(cfg.brain_substeps):
                    brain.step(I_ext)

                # 3. Моторика и физика
                target_action, deltas = decoder.decode(leg_loads=leg_loads)
                env.step(target_action)

                if step % cfg.render_every == 0:
                    viewer.cam.lookat[:] = env.sim.mj_data.xpos[body.thorax_id]
                    viewer.sync()

                if step % 500 == 0:
                    pos = env.sim.mj_data.xpos[body.thorax_id]
                    print(
                        f"Шаг {step:05d} | Спайков: {int(brain.spikes.sum().item()):4d} | "
                        f"Глаза L/R: {vis_lr[0]:.2f}/{vis_lr[1]:.2f} | "
                        f"DNa L/R: {brain.left_steer_rate:.3f}/{brain.right_steer_rate:.3f} | "
                        f"Позиция: [{pos[0]:+.2f}, {pos[1]:+.2f}, {pos[2]:+.2f}]"
                    )

                step += 1
    finally:
        env.close()
        print("[System] Симуляция завершена.")


if __name__ == "__main__":
    main()