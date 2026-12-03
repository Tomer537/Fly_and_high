import os
import mediapy as media
from flygym import Simulation
from flygym.compose import FlatGroundWorld, NeuroMechFly
from flygym.utils.math import Rotation3D

def run_simulation(steps=5000, output_dir="logs/videos"):
    print("Создаём мир и муху...")
    
    # Создаём муху
    fly = NeuroMechFly(name="0")
    fly.colorize()

    # Камера
    body_cam = fly.add_tracking_camera(
        name="body_cam",
        pos_offset=(-0.5, -7.5, 0.0),
        rotation=Rotation3D("euler", (1.57, 0.0, 0.0)),
        fovy=30.0,
    )

    # Мир
    world = FlatGroundWorld()
    spawn_rot = Rotation3D(format="quat", values=[1, 0, 0, 0])
    world.add_fly(fly, [0, 0, 0.8], spawn_rot)

    # Симуляция
    sim = Simulation(world=world, timestep=1e-4)
    renderer = sim.set_renderer(
        [body_cam],
        camera_res=(640, 480),
        playback_speed=1.0,
        output_fps=25,
    )

    print("Запускаем симуляцию...")
    sim.warmup()

    for i in range(steps):
        sim.step()
        if i % 1000 == 0:
            print(f"Шаг {i} из {steps}")

    sim.close()

    # Сохранение
    os.makedirs(output_dir, exist_ok=True)
    video_path = os.path.join(output_dir, "basic_sim.mp4")
    
    # Тот самый исправленный ключ камеры
    frames = renderer.frames[body_cam.name] 
    media.write_video(video_path, frames, fps=25)

    print(f"\n✅ Готово! Видео сохранено по пути: {video_path}")
    return video_path