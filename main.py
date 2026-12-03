import os
import time
import numpy as np
import mujoco.viewer

from configs.sim_config import SimConfig
from body.fly_model import FlyBody
from environment.world import FlyWorld
from brain.neural_simulator import BANCBrainSimulator
from sensors.proprioception import ProprioceptionSensor
from sensors.vision import VisionSensor
from sensors.olfaction import OlfactionSensor
from integration.body_to_brain import BodyToBrainEncoder
from integration.brain_to_body import BrainToBodyDecoder


def main():
    cfg = SimConfig()

    body = FlyBody(kp=cfg.kp_actuator)
    env = FlyWorld(body)
    env.sim.mj_model.opt.timestep = cfg.physics_dt

    brain = BANCBrainSimulator(cfg, dt=env.dt)
    proprio = ProprioceptionSensor(body, env.sim)
    vision = VisionSensor(body)
    olfaction = OlfactionSensor(body)
    encoder = BodyToBrainEncoder(brain)
    decoder = BrainToBodyDecoder(brain, body.actuated_dof_objs, body.neutral_action)

    walking_dns = [k for k in brain.dn_by_type.keys() if k.startswith(cfg.dn_prefixes)]
    print(f"[System] Режим Real-Time: dt={env.dt*1000:.2f} мс | Цель: 1.00x RT")

    hunger: float = 0.85
    state: str = "FORAGING"

    try:
        env.warmup(cfg.warmup_steps)

        with mujoco.viewer.launch_passive(env.sim.mj_model, env.sim.mj_data) as viewer:
            viewer.cam.lookat[:] = env.sim.mj_data.xpos[body.thorax_id]
            viewer.cam.distance = 9.0
            viewer.cam.elevation = -35.0
            viewer.cam.azimuth = 145.0

            step = 0
            vis_lr = (0.0, 0.0)
            odor_l, odor_r, odor_conc = 0.0, 0.0, 0.0
            frame_interval = 1.0 / cfg.target_fps
            t_start = time.perf_counter()
            t_last_frame = t_start
            t_last_log = t_start
            sim_time_last_log = 0.0

            while viewer.is_running():
                pos = env.sim.mj_data.xpos[body.thorax_id]

                # 1. Быстрая проприоцепция на каждом шаге; зрение и обоняние — раз в 4 мс
                leg_angles, leg_vels, leg_loads = proprio.read(env.sim)
                if step % cfg.sensor_every == 0:
                    vis_lr = vision.read(env.sim, env.obstacles)
                    odor_l, odor_r, odor_conc = olfaction.read(env.sim, env.food_sources)

                # 2. Автономная мотивация (голод -> поиск -> еда -> отдых)
                nearest_food = None
                nearest_dist = 999.0
                for food in env.food_sources:
                    if food["amount"] > 0.05:
                        d = float(np.linalg.norm(pos[:2] - np.array(food["pos"][:2])))
                        if d < nearest_dist:
                            nearest_dist = d
                            nearest_food = food

                if state == "FORAGING":
                    hunger = min(1.0, hunger + 0.03 * env.dt)
                    motivation = float(np.clip(0.55 + 0.45 * hunger + 0.25 * odor_conc, 0.0, 1.1))
                    if nearest_food is not None and nearest_dist < 1.65 and hunger > 0.25:
                        state = "FEEDING"
                elif state == "FEEDING":
                    motivation = 0.0
                    if nearest_food is not None and nearest_food["amount"] > 0.05:
                        nearest_food["amount"] = max(0.0, nearest_food["amount"] - 0.65 * env.dt)
                        hunger = max(0.0, hunger - 1.1 * env.dt)
                    if hunger <= 0.05 or nearest_food is None or nearest_food["amount"] <= 0.05:
                        state = "RESTING"
                else:
                    motivation = 0.0
                    hunger = min(1.0, hunger + 0.25 * env.dt)
                    if hunger >= 0.60:
                        state = "FORAGING"

                # 3. Шаг мозга BANC v888
                I_ext = encoder.encode(
                    leg_angles,
                    leg_vels,
                    leg_loads,
                    vision_lr=vis_lr,
                    olfaction_lr=(odor_l, odor_r),
                    motivation_drive=motivation,
                    dn_drive_types=walking_dns,
                )
                brain.step(I_ext)

                # 4. Быстрый шаг физики MuJoCo (без Python-обёрток)
                target_action, _ = decoder.decode(
                    leg_loads=leg_loads,
                    odor_lr=(odor_l, odor_r),
                    vis_lr=vis_lr,
                    is_feeding=(state == "FEEDING" or state == "RESTING"),
                )
                env.step_fast(target_action)

                now = time.perf_counter()
                sim_time = (step + 1) * env.dt

                # Выравнивание до 1.0x RT, если симуляция идёт быстрее реального времени
                if cfg.realtime_cap:
                    ahead = sim_time - (now - t_start)
                    if ahead > 0.001:
                        time.sleep(ahead)
                        now = time.perf_counter()

                if (now - t_last_frame) >= frame_interval:
                    viewer.cam.lookat[:] = env.sim.mj_data.xpos[body.thorax_id]
                    viewer.sync()
                    t_last_frame = now

                if (now - t_last_log) >= 1.0:
                    rt_factor = (sim_time - sim_time_last_log) / (now - t_last_log)
                    print(
                        f"t={sim_time:5.2f}s | {rt_factor:4.2f}x RT | [{state:<8}] Голод: {hunger:.2f} | "
                        f"Запах L/R: {odor_l:.2f}/{odor_r:.2f} | Позиция: [{pos[0]:+.2f}, {pos[1]:+.2f}, {pos[2]:+.2f}]"
                    )
                    t_last_log = now
                    sim_time_last_log = sim_time

                step += 1
    finally:
        env.close()
        print("[System] Симуляция завершена.")
        os._exit(0)


if __name__ == "__main__":
    main()