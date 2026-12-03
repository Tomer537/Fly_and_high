import pandas as pd

neurons_path = "data/raw/neurons.csv"
conns_path = "data/raw/connections_princeton.csv"

# Читаем с учетом gzip-сжатия
neurons = pd.read_csv(neurons_path, compression="gzip", low_memory=False)
conns = pd.read_csv(conns_path, compression="gzip", low_memory=False)

print(f"Всего нейронов в BANC v888: {len(neurons):,}")
print(f"Всего пар связей:          {len(conns):,}")
print(f"Всего синапсов (сумма):    {conns['syn_count'].sum():,}" if "syn_count" in conns.columns else "")

print("\nКолонки в neurons.csv:", list(neurons.columns))
print("Колонки в connections_princeton.csv:", list(conns.columns))

# Смотрим распределение по суперклассам (сенсорные, моторные, нисходящие и т.д.)
for col in ["super_class", "class", "cell_class", "region", "flow"]:
    if col in neurons.columns:
        print(f"\nРаспределение по '{col}':")
        print(neurons[col].value_counts(dropna=False).head(15))