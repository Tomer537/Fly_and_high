
import os

# Для интерактивного окна используем обычный графический режим,
# а не EGL для фонового рендеринга.
os.environ.pop("MUJOCO_GL", None)
os.environ.pop("PYOPENGL_PLATFORM", None)

from flygym import Simulation
from flygym.compose import FlatGroundWorld, NeuroMechFly
from flygym.utils.math import Rotation3D
from flygym.rendering import launch_interactive_viewer


def main():
    print("Создаём муху...")

    # 1. Создаём тело мухи
    fly = NeuroMechFly(name="0")
    fly.colorize()

    # 2. Создаём мир
    world = FlatGroundWorld()

    spawn_rot = Rotation3D(
        format="quat",
        values=[1, 0, 0, 0]
    )

    world.add_fly(fly, [0, 0, 0.8], spawn_rot)

    # 3. Создаём симуляцию
    sim = Simulation(
        world=world,
        timestep=1e-4
    )

    try:
        print("Запускаем интерактивный просмотрщик...")

        # 4. Открываем графическое окно MuJoCo
        launch_interactive_viewer(
            sim.mj_model,
            sim.mj_data,
            init_keyframe=None
        )

    finally:
        sim.close()
        print("Симуляция завершена.")


if __name__ == "__main__":
    main()
