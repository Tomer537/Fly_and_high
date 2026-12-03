import pandas as pd

neurons = pd.read_csv("data/raw/neurons.csv", compression="gzip", low_memory=False)
conns = pd.read_csv("data/raw/connections_princeton.csv", compression="gzip", low_memory=False)

cols_to_check = ["Super Class", "Class", "Sub Class", "Body Part", "Function", "Nerve", "Soma side"]
for col in cols_to_check:
    print(f"\n--- {col} (топ-20 значений) ---")
    print(neurons[col].value_counts(dropna=False).head(20))

print("\n--- Типы нейромедиаторов в connections_princeton.csv ---")
print(conns["nt_type"].value_counts(dropna=False))

print("\n--- Примеры мотонейронов (Motor) ---")
motors = neurons[neurons["Super Class"].astype(str).str.contains("motor", case=False, na=False)]
print(f"Всего мотонейронов: {len(motors)}")
print(motors[["Root ID", "Class", "Sub Class", "Body Part", "Function", "Nerve", "Soma side", "Primary Cell Type"]].head(25).to_string())

print("\n--- Примеры сенсорных нейронов (Sensory) ---")
sensory = neurons[neurons["Super Class"].astype(str).str.contains("sensory", case=False, na=False)]
print(f"Всего сенсорных нейронов: {len(sensory)}")
print(sensory[["Root ID", "Class", "Sub Class", "Body Part", "Function", "Nerve", "Soma side", "Primary Cell Type"]].head(25).to_string())