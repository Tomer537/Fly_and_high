import os
# Бэкенд EGL для работы без окна
os.environ["MUJOCO_GL"] = "egl"
os.environ["PYOPENGL_PLATFORM"] = "egl"

from src.sim.basic_sim import run_simulation

if __name__ == "__main__":
    run_simulation()