
import os

# Настраиваем EGL до импорта библиотек рендеринга
os.environ["MUJOCO_GL"] = "egl"
os.environ["PYOPENGL_PLATFORM"] = "egl"

import mediapy as media

from flygym import Simulation
from flygym.compose import FlatGroundWorld, NeuroMechFly
from flygym.utils.math import Rotation3D


def main():
    print("Создаём мир и муху...")

    # 1. Создаём муху
    fly = NeuroMechFly(name="0")
    fly.colorize()

    # 2. Создаём камеру
    body_cam = fly.add_tracking_camera(
        name="body_cam",
        pos_offset=(-0.5, -7.5, 0.0),
        rotation=Rotation3D("euler", (1.57, 0.0, 0.0)),
        fovy=30.0,
    )

    # 3. Создаём мир и добавляем муху
    world = FlatGroundWorld()

    spawn_rot = Rotation3D(
        format="quat",
        values=[1, 0, 0, 0]
    )

    world.add_fly(fly, [0, 0, 0.8], spawn_rot)

    # 4. Создаём симуляцию
    sim = Simulation(
        world=world,
        timestep=1e-4
    )

    # 5. Настраиваем рендерер
    renderer = sim.set_renderer(
        [body_cam],
        camera_res=(640, 480),
        playback_speed=1.0,
        output_fps=25,
    )

    # 6. Запускаем симуляцию
    print("Запускаем симуляцию...")
    sim.warmup()

    steps = 5000

    for i in range(steps):
        sim.step()
        sim.render_as_needed()

        if i % 1000 == 0:
            print(f"Шаг {i} из {steps}")

    # 7. Проверяем камеры
    camera_key = body_cam.name

    print(f"\nИмя камеры: {camera_key}")
    print(f"Доступные камеры: {list(renderer.frames.keys())}")

    # 8. Получаем кадры
    frames = renderer.frames[camera_key]

    if not frames:
        raise RuntimeError(
            f"Камера '{camera_key}' не записала ни одного кадра!"
        )

    print(f"Количество кадров: {len(frames)}")
    print(f"Размер кадра: {frames[0].shape}")
    print(f"Тип данных: {frames[0].dtype}")

    # 9. Сохраняем видео
    output_dir = os.path.abspath("logs/videos")
    os.makedirs(output_dir, exist_ok=True)

    video_path = os.path.join(
        output_dir,
        "basic_sim.mp4"
    )

    media.write_video(
        video_path,
        frames,
        fps=25
    )

    print(f"\n✅ Видео сохранено: {video_path}")

    # 10. Закрываем симуляцию
    sim.close()


if __name__ == "__main__":
    main()
