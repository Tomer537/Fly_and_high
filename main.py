import time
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
    env.sim.mj_model.opt.timestep = cfg.physics_dt

    brain = BANCBrainSimulator(cfg, dt=env.dt)
    proprio = ProprioceptionSensor(body)
    vision = VisionSensor(body)
    encoder = BodyToBrainEncoder(brain)
    decoder = BrainToBodyDecoder(brain, body.actuated_dof_objs, body.neutral_action)

    walking_dns = [k for k in brain.dn_by_type.keys() if k.startswith(cfg.dn_prefixes)]
    print(f"[System] Шаг физики dt={env.dt*1000:.2f} мс | Цель: 1.0x Real-Time ({cfg.target_fps:.0f} FPS)")

    try:
        env.warmup(cfg.warmup_steps)

        with mujoco.viewer.launch_passive(env.sim.mj_model, env.sim.mj_data) as viewer:
            viewer.cam.lookat[:] = env.sim.mj_data.xpos[body.thorax_id]
            viewer.cam.distance = 8.0
            viewer.cam.elevation = -30.0
            viewer.cam.azimuth = 145.0

            step = 0
            vis_lr = (0.0, 0.0)
            frame_interval = 1.0 / cfg.target_fps
            t_start = time.perf_counter()
            t_last_frame = t_start
            t_last_log = t_start
            sim_time_last_log = 0.0

            while viewer.is_running():
                # 1. Проприоцепция на каждом шаге, зрение — раз в 20 мс (50 Гц)
                leg_angles, leg_vels, leg_loads = proprio.read(env.sim)
                if step % cfg.vision_every == 0:
                    vis_lr = vision.read(env.sim)

                active_dns = walking_dns if step > cfg.dn_start_step else None
                I_ext = encoder.encode(
                    leg_angles,
                    leg_vels,
                    leg_loads,
                    vision_lr=vis_lr,
                    dn_drive_types=active_dns,
                )

                # 2. Шаг мозга BANC v888
                for _ in range(cfg.brain_substeps):
                    brain.step(I_ext)

                # 3. Моторика и физика
                target_action, _ = decoder.decode(leg_loads=leg_loads)
                env.step(target_action)

                now = time.perf_counter()
                sim_time = (step + 1) * env.dt

                # Если симуляция обгоняет реальное время — выравниваем до 1.0x RT
                if cfg.realtime_cap:
                    ahead = sim_time - (now - t_start)
                    if ahead > 0.001:
                        time.sleep(ahead)
                        now = time.perf_counter()

                # Отрисовка строго 60 кадров/сек по реальным часам
                if (now - t_last_frame) >= frame_interval:
                    viewer.cam.lookat[:] = env.sim.mj_data.xpos[body.thorax_id]
                    viewer.sync()
                    t_last_frame = now

                # Лог раз в 1.0 секунду реального времени
                if (now - t_last_log) >= 1.0:
                    rt_factor = (sim_time - sim_time_last_log) / (now - t_last_log)
                    pos = env.sim.mj_data.xpos[body.thorax_id]
                    print(
                        f"t={sim_time:5.2f}s | Скорость: {rt_factor:4.2f}x RT | "
                        f"Спайков: {int(brain.spikes.sum().item()):4d} | "
                        f"Глаза L/R: {vis_lr[0]:.2f}/{vis_lr[1]:.2f} | "
                        f"Позиция: [{pos[0]:+.2f}, {pos[1]:+.2f}, {pos[2]:+.2f}]"
                    )
                    t_last_log = now
                    sim_time_last_log = sim_time

                step += 1
    finally:
        env.close()
        print("[System] Симуляция завершена.")


if __name__ == "__main__":
    main()