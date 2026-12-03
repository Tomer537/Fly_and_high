import mujoco
from flygym import Simulation
from flygym.anatomy import ContactBodiesPreset
from flygym.compose import ActuatorType, FlatGroundWorld
from flygym.utils.math import Rotation3D
from body.fly_model import FlyBody


class FlyWorld:
    """Окружение MuJoCo с плоской поверхностью, визуальными ориентирами и мухой."""

    def __init__(self, body: FlyBody):
        self.body = body
        self.world = FlatGroundWorld()

        # В этой версии flygym mjcf_root является объектом mujoco.MjSpec (MjsBody -> add_body/add_geom)
        root = self.world.mjcf_root
        landmarks = [
            ("pillar_left", [4.5, 1.4, 1.5], [0.10, 0.10, 0.12, 1.0]),    # тёмный столб слева впереди
            ("pillar_right", [8.0, -1.8, 1.5], [0.85, 0.20, 0.15, 1.0]),  # красный столб справа дальше
            ("pillar_far", [13.0, 1.2, 1.5], [0.15, 0.55, 0.85, 1.0]),    # синий столб вдалеке
        ]
        for name, pos, rgba in landmarks:
            b = root.worldbody.add_body(name=name, pos=pos)
            b.add_geom(
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                size=[0.55, 1.5, 0.0],
                rgba=rgba,
            )

        self.world.add_fly(
            body.fly,
            [0, 0, 0.85],
            Rotation3D(format="quat", values=[1, 0, 0, 0]),
            bodysegs_with_ground_contact=ContactBodiesPreset.LEGS_THORAX_ABDOMEN_HEAD,
        )
        self.sim = Simulation(self.world)
        self.sim = Simulation(self.world)
        self.sim.mj_model.vis.map.force = 1e-8
        self.body.bind_simulation(self.sim)

    @property
    def dt(self) -> float:
        return float(self.sim.mj_model.opt.timestep)

    def warmup(self, steps: int = 200) -> None:
        self.sim.set_actuator_inputs(self.body.name, ActuatorType.POSITION, self.body.neutral_action)
        for _ in range(steps):
            self.sim.step()

    def step(self, target_action) -> None:
        self.sim.set_actuator_inputs(self.body.name, ActuatorType.POSITION, target_action)
        self.sim.step()

    def close(self) -> None:
        self.sim.close()