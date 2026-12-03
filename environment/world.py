import mujoco
from flygym import Simulation
from flygym.anatomy import ContactBodiesPreset
from flygym.compose import ActuatorType, FlatGroundWorld
from flygym.utils.math import Rotation3D
from body.fly_model import FlyBody


class FlyWorld:
    """Окружение MuJoCo с оптимизированными коллизиями для работы в реальном времени."""

    def __init__(self, body: FlyBody):
        self.body = body
        self.world = FlatGroundWorld()
        root = self.world.mjcf_root

        self.obstacles = [
            (5.5, 1.8, 0.45),
            (10.0, -2.0, 0.45),
        ]
        for idx, (ox, oy, rad) in enumerate(self.obstacles):
            b = root.worldbody.add_body(name=f"pillar_{idx}", pos=[ox, oy, 1.5])
            b.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[rad, 1.5, 0.0], rgba=[0.18, 0.18, 0.22, 1.0])

        self.food_sources = [
            {"name": "food_0", "pos": [4.2, -2.5, 0.15], "radius": 5.5, "amount": 1.0},
            {"name": "food_1", "pos": [8.5, 2.8, 0.15], "radius": 6.5, "amount": 1.0},
            {"name": "food_2", "pos": [13.0, -2.2, 0.15], "radius": 7.0, "amount": 1.0},
        ]
        for food in self.food_sources:
            fb = root.worldbody.add_body(name=food["name"], pos=food["pos"])
            fb.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.45, 0.0, 0.0], rgba=[0.95, 0.72, 0.10, 1.0])

        contact_preset = getattr(ContactBodiesPreset, "LEGS_TARSUS_ONLY", ContactBodiesPreset.LEGS_THORAX_ABDOMEN_HEAD)
        self.world.add_fly(
            body.fly,
            [0, 0, 0.85],
            Rotation3D(format="quat", values=[1, 0, 0, 0]),
            bodysegs_with_ground_contact=contact_preset,
        )
        self.sim = Simulation(self.world)

        # 1. Сбалансированное трение и мягкое демпфирование под dt = 0.0005 с
        m = self.sim.mj_model
        # Критическое демпфирование суставов ног (без тряски)
        m.dof_damping[6:] = 0.12
        m.dof_armature[6:] = 1e-4

        # Высокое сцепление тарзусов с полом (убирает проскальзывание при толчке)
        m.geom_friction[:, 0] = 3.5    # трение скольжения (было 1.4)
        m.geom_friction[:, 1] = 0.25   # крутильное трение (убирает проворот на месте)
        m.geom_friction[:, 2] = 0.05   # трение качения
        m.geom_solref[:, 0] = 0.010    # более жёсткий вертикальный упор (10 мс)
        m.geom_solref[:, 1] = 1.1

        # 2. Оптимизация коллизий: оставляем столкновения ТОЛЬКО для пола и кончиков лапок (tarsus),
        # отключая проверку сотен мешей крыльев/головы/торакса -> ускорение MuJoCo в 4-5 раз!
        for g_id in range(m.ngeom):
            g_name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g_id) or ""
            b_id = m.geom_bodyid[g_id]
            b_name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b_id) or ""
            is_ground = "ground" in g_name.lower() or "floor" in g_name.lower() or b_id == 0
            is_tarsus = "tarsus" in b_name.lower() or "tarsus" in g_name.lower()
            if not (is_ground or is_tarsus):
                m.geom_contype[g_id] = 0
                m.geom_conaffinity[g_id] = 0

        m.vis.map.force = 1e-8
        self.body.bind_simulation(self.sim)

    @property
    def dt(self) -> float:
        return float(self.sim.mj_model.opt.timestep)

    def warmup(self, steps: int = 80) -> None:
        self.sim.set_actuator_inputs(self.body.name, ActuatorType.POSITION, self.body.neutral_action)
        for _ in range(steps):
            self.sim.step()

    def step_fast(self, target_action) -> None:
        """Прямой шаг MuJoCo без накладных расходов Python-обёрток."""
        self.sim.mj_data.ctrl[: len(target_action)] = target_action
        mujoco.mj_step(self.sim.mj_model, self.sim.mj_data)

    def close(self) -> None:
        self.sim.close()