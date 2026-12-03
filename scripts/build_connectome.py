import os
import numpy as np
import pandas as pd
import torch

os.makedirs("data/processed", exist_ok=True)

print("1. Загружаем таблицы BANC v888...")
neurons = pd.read_csv("data/raw/neurons.csv", compression="gzip", low_memory=False)
conns = pd.read_csv("data/raw/connections_princeton.csv", compression="gzip", low_memory=False)

invalid_classes = {"glia", "trachea", "not_a_neuron"}
neurons = neurons[~neurons["Super Class"].isin(invalid_classes)].reset_index(drop=True)

neurons["idx"] = np.arange(len(neurons), dtype=np.int64)
id_to_idx = dict(zip(neurons["Root ID"], neurons["idx"]))
num_neurons = len(neurons)
print(f"Активных нейронов в графе: {num_neurons:,}")

nt_series = neurons["Verified NT type"].fillna(neurons["Predicted NT type"]).fillna("unknown").str.lower()

def get_nt_sign(nt_str: str) -> float:
    primary = nt_str.split(",")[0].strip()
    if primary in {"ach", "acetylcholine"}:
        return 1.0
    if primary in {"gaba", "glut", "glutamate", "glycine", "hist", "histamine"}:
        return -1.0
    return 0.0

nt_signs = np.array([get_nt_sign(s) for s in nt_series], dtype=np.float32)

print("2. Строим разреженную матрицу синаптических весов W...")
pre_idx = conns["pre_root_id"].map(id_to_idx)
post_idx = conns["post_root_id"].map(id_to_idx)
valid_mask = pre_idx.notna() & post_idx.notna()

pre_arr = pre_idx[valid_mask].astype(np.int64).to_numpy()
post_arr = post_idx[valid_mask].astype(np.int64).to_numpy()
syn_counts = conns.loc[valid_mask, "syn_count"].astype(np.float32).to_numpy()

weights = syn_counts * nt_signs[pre_arr]
nz = weights != 0
indices = torch.tensor(np.vstack([post_arr[nz], pre_arr[nz]]), dtype=torch.long)
values = torch.tensor(weights[nz], dtype=torch.float32)

W = torch.sparse_coo_tensor(indices, values, size=(num_neurons, num_neurons)).coalesce()
print(f"Ненулевых синаптических связей в матрице W: {W._nnz():,}")

print("3. Извлекаем популяции мотонейронов, проприоцепторов, фоторецепторов и DN...")
leg_map = {"front_leg": "F", "middle_leg": "M", "hind_leg": "H"}
side_map = {"left": "L", "right": "R"}

# А. Мотонейроны ног
motor_groups = {}
leg_motors = neurons[
    (neurons["Super Class"] == "motor") &
    (neurons["Body Part"].isin(leg_map.keys())) &
    (neurons["Soma side"].isin(side_map.keys()))
]
for _, row in leg_motors.iterrows():
    leg_code = f"{side_map[row['Soma side']]}{leg_map[row['Body Part']]}"
    key = f"{leg_code}:{row['Function']}"
    motor_groups.setdefault(key, []).append(int(row["idx"]))

# Б. Проприоцепция ног
sensory_groups = {}
leg_sensors = neurons[
    (neurons["Body Part"].isin(leg_map.keys())) &
    (neurons["Soma side"].isin(side_map.keys())) &
    (neurons["Function"].astype(str).str.contains("proprioception", na=False))
]
for _, row in leg_sensors.iterrows():
    leg_code = f"{side_map[row['Soma side']]}{leg_map[row['Body Part']]}"
    func = str(row["Function"])
    if "mechanical_strain" in func:
        modality = "strain"
    elif "direction" in func:
        modality = "velocity"
    else:
        modality = "angle"
    sensory_groups.setdefault(f"{leg_code}:{modality}", []).append(int(row["idx"]))

# В. Фоторецепторы сетчатки (левый и правый глаз)
retina_neurons = neurons[
    (neurons["Class"] == "photoreceptor_neuron") &
    (neurons["Soma side"].isin(side_map.keys()))
]
for _, row in retina_neurons.iterrows():
    side = side_map[row["Soma side"]]
    sensory_groups.setdefault(f"{side}:retina", []).append(int(row["idx"]))

olf_neurons = neurons[
    (neurons["Class"] == "olfactory_receptor_neuron") &
    (neurons["Soma side"].isin(side_map.keys()))
]
for _, row in olf_neurons.iterrows():
    side = side_map[row["Soma side"]]
    sensory_groups.setdefault(f"{side}:olfactory", []).append(int(row["idx"]))

# Г. Нисходящие нейроны (общие и разделённые по сторонам L:/R: для руления)
dn_neurons = neurons[neurons["Super Class"] == "descending"]
dn_by_type = {}
dn_by_side = {}
for _, row in dn_neurons.iterrows():
    ctype = str(row["Primary Cell Type"])
    if not ctype or ctype == "nan":
        continue
    idx_val = int(row["idx"])
    dn_by_type.setdefault(ctype, []).append(idx_val)
    s_raw = str(row["Soma side"]).lower()
    if s_raw in side_map:
        dn_by_side.setdefault(f"{side_map[s_raw]}:{ctype}", []).append(idx_val)

payload = {
    "W": W,
    "num_neurons": num_neurons,
    "motor_groups": motor_groups,
    "sensory_groups": sensory_groups,
    "dn_by_type": dn_by_type,
    "dn_by_side": dn_by_side,
}
torch.save(payload, "data/processed/banc_v888_brain.pt")

print(f"Фоторецепторы: L={len(sensory_groups.get('L:retina', []))}, R={len(sensory_groups.get('R:retina', []))}")
print(f"Рулевые DN (пример): L:DNa01={len(dn_by_side.get('L:DNa01', []))}, R:DNa01={len(dn_by_side.get('R:DNa01', []))}, L:DNa02={len(dn_by_side.get('L:DNa02', []))}, R:DNa02={len(dn_by_side.get('R:DNa02', []))}")
print("Файл успешно обновлён: data/processed/banc_v888_brain.pt")