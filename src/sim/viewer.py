from flygym import Simulation
from flygym.compose import FlatGroundWorld, NeuroMechFly
from flygym.utils.math import Rotation3D
from flygym.rendering import launch_interactive_viewer

def run_viewer():
    print("Создаём мир и муху для интерактивного просмотра...")
    fly = NeuroMechFly(name="0")
    fly.colorize()
    
    world = FlatGroundWorld()
    spawn_rot = Rotation3D(format="quat", values=[1, 0, 0, 0])
    world.add_fly(fly, [0, 0, 0.8], spawn_rot)

    sim = Simulation(world=world, timestep=1e-4)

    print("Открываем окно MuJoCo...")
    try:
        launch_interactive_viewer(
            sim.mj_model,
            sim.mj_data,
            init_keyframe=None
        )
    finally:
        sim.close()
        print("Симуляция завершена.")