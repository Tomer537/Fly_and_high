LEGS = ("LF", "LM", "LH", "RF", "RM", "RH")

# Триподальные группы дрозофилы
TRIPOD_A = {"LF", "RM", "LH"}
TRIPOD_B = {"RF", "LM", "RH"}


def build_motor_to_dof_mapping(actuated_dof_objs: list) -> list[tuple[int, str, str, list[str], list[str]]]:
    """
    Связывает 42 сустава ног NeuroMechFly 2.0 с мотонейронами BANC v888
    строго по имени дочернего сегмента (child.name) и оси вращения (axis.value).
    """
    mapping = []
    for dof_idx, dof_obj in enumerate(actuated_dof_objs):
        child = getattr(getattr(dof_obj, "child", None), "name", "").lower()
        axis_obj = getattr(dof_obj, "axis", None)
        axis = getattr(axis_obj, "value", str(axis_obj)).lower()

        leg = next((l for l in LEGS if child.startswith(f"{l.lower()}_")), None)
        if not leg:
            continue

        ext_keys, flex_keys = [], []
        role = "other"

        if child.endswith("_coxa"):
            if axis == "roll":
                role = "coxa_roll"  # главный рычаг выноса ноги вперёд-назад (-dX при +angle)
                ext_keys = [f"{leg}:leg_motor,move_coxa_anterior"]
                flex_keys = [f"{leg}:leg_motor,move_coxa_posterior"]
            elif axis == "yaw":
                role = "coxa_yaw"
                ext_keys = [f"{leg}:leg_motor,move_coxa_anterior"]
                flex_keys = [f"{leg}:leg_motor,move_coxa_posterior"]
            elif axis == "pitch":
                role = "coxa_pitch"
                ext_keys = [f"{leg}:leg_motor,move_coxa_medial"]
                flex_keys = [f"{leg}:leg_motor,move_coxa_posterior_lateral"]

        elif "trochanterfemur" in child:
            if axis == "pitch":
                role = "femur_pitch"  # подъём/опускание бедра (отрыв лапки от земли)
                ext_keys = [
                    f"{leg}:extend_coxa_trochanter_joint,leg_motor",
                    f"{leg}:extend_coxa_trochanter_joint,jump_escape",
                ]
                flex_keys = [f"{leg}:flex_coxa_trochanter_joint,leg_motor"]
            elif axis == "roll":
                role = "femur_roll"
                ext_keys = [f"{leg}:extend_coxa_trochanter_joint,leg_motor"]
                flex_keys = [f"{leg}:flex_coxa_trochanter_joint,leg_motor"]

        elif child.endswith("_tibia"):
            role = "tibia_pitch"  # сгибание/разгибание голени
            ext_keys = [f"{leg}:extend_femur_tibia_joint,leg_motor"]
            flex_keys = [f"{leg}:flex_femur_tibia_joint,leg_motor"]

        elif "tarsus" in child:
            role = "tarsus_pitch"
            ext_keys = [f"{leg}:extend_tibia_tarsus_joint,leg_motor"]
            flex_keys = [
                f"{leg}:flex_tibia_tarsus_joint,leg_motor",
                f"{leg}:leg_motor,pull_long_tendon",
            ]

        if ext_keys or flex_keys:
            mapping.append((dof_idx, leg, role, ext_keys, flex_keys))

    return mapping