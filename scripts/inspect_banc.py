import pandas as pd
from pathlib import Path

folder = Path("data/source_banc_v888")

meta_path = folder / "banc_888_meta.feather"
edges_path = folder / "banc_888_edgelist_simple_v2.feather"

for path in [meta_path, edges_path]:
    if not path.is_file():
        raise FileNotFoundError(path)

meta = pd.read_feather(meta_path)
edges = pd.read_feather(edges_path)

print("BANC v888")
print("=" * 55)

print("Metadata neurons:", f"{len(meta):,}")
print("Unique neuron IDs:", f"{meta['banc_888_id'].nunique():,}")

print("\nSuperclasses:")
print(meta["super_class"].value_counts(dropna=False).to_string())

print("\nConnectivity:")
print("Edges:", f"{len(edges):,}")
print("Unique presynaptic neurons:", f"{edges['pre'].nunique():,}")
print("Unique postsynaptic neurons:", f"{edges['post'].nunique():,}")
print("Total synapse count:", f"{edges['count'].sum():,}")

print("\nData columns:")
print("Metadata:", list(meta.columns))
print("Edges:", list(edges.columns))
