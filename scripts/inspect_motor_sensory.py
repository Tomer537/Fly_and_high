import pandas as pd

neurons = pd.read_csv("data/raw/neurons.csv", compression="gzip", low_memory=False)

print("=== Нейромедиаторы в neurons.csv ===")
nt = neurons["Verified NT type"].fillna(neurons["Predicted NT type"])
print(nt.value_counts(dropna=False))

print("\n=== Все функции мотонейронов (Super Class == 'motor') ===")
motors = neurons[neurons["Super Class"] == "motor"]
print(motors.groupby(["Body Part", "Function"], dropna=False).size().to_string())

print("\n=== Проприоцептивные сенсоры ног (Body Part in legs & proprioception) ===")
legs = ["front_leg", "middle_leg", "hind_leg"]
leg_sens = neurons[
    (neurons["Body Part"].isin(legs)) &
    (neurons["Function"].astype(str).str.contains("proprioception", na=False))
]
print(leg_sens.groupby(["Body Part", "Class", "Function"], dropna=False).size().to_string())