import numpy as np
import mujoco
from body.fly_model import FlyBody
from environment.world import FlyWorld
from nervous_system.motor_pathways import LEGS


def main():
    body = FlyBody(kp=60.0)
    env = FlyWorld(body)
    sim = env.sim

    try:
        env.warmup(200)
        base_angles = sim.get_joint_angles(body.name)[body.actuated_idx].copy()

        tip_ids = {}
        for b_id in range(sim.mj_model.nbody):
            b_name = mujoco.mj_id2name(sim.mj_model, mujoco.mjtObj.mjOBJ_BODY, b_id)
            if not b_name:
                continue
            low = b_name.lower()
            for leg in LEGS:
                if leg.lower() in low and "tarsus" in low:
                    tip_ids[leg] = (b_id, b_name)

        print("\n=== Проверка знаков всех 42 суставов при сдвиге на +0.30 рад ===")
        print(f"{'Нога':<4} | {'Сустав':<26} | {'dX (вперёд)':>12} | {'dY (влево)':>11} | {'dZ (вверх)':>11}")
        print("-" * 76)

        for leg in LEGS:
            b_id, _ = tip_ids[leg]
            for dof_idx in body.leg_dof_indices[leg]:
                dof_name = body.actuated_dofs[dof_idx]

                env.warmup(80)
                p0 = sim.mj_data.xpos[b_id].copy()

                test_action = base_angles.copy()
                test_action[dof_idx] += 0.30
                for _ in range(120):
                    env.step(test_action)

                p1 = sim.mj_data.xpos[b_id].copy()
                dp = p1 - p0
                print(f"{leg:<4} | {dof_name:<26} | {dp[0]:+12.4f} | {dp[1]:+11.4f} | {dp[2]:+11.4f}")
            print("-" * 76)
    finally:
        env.close()


if __name__ == "__main__":
    main()