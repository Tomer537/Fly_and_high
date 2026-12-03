#!/usr/bin/env python3

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc
import torch


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "source_banc_v888"
META_FILE = DATA_DIR / "banc_888_meta.feather"
EDGES_FILE = DATA_DIR / "banc_888_edgelist_simple_v2.feather"

DEFAULT_OUTPUT = ROOT / "data" / "processed" / "banc_v888_brain_official.pt"

EXCLUDED_CLASSES = {"glia", "trachea", "not_a_neuron"}

LEG_MAP = {
    "front_leg": "F",
    "middle_leg": "M",
    "hind_leg": "H",
}

SIDE_MAP = {
    "left": "L",
    "right": "R",
}


def clean_text(value):
    if value is None or pd.isna(value):
        return None

    value = str(value).strip()

    if not value or value.lower() == "nan":
        return None

    return value


def neurotransmitter_sign(value):
    value = clean_text(value)

    if value is None:
        return 0.0

    primary = value.split(",")[0].strip().lower()

    if primary in {"ach", "acetylcholine"}:
        return 1.0

    if primary in {
        "gaba",
        "glut",
        "glutamate",
        "glycine",
        "hist",
        "histamine",
    }:
        return -1.0

    return 0.0


def build_groups(neurons: pd.DataFrame):
    motor_groups = {}
    sensory_groups = {}
    dn_by_type = {}
    dn_by_side = {}

    motor_mask = (
        neurons["super_class"].eq("motor")
        & neurons["body_part_effector"].isin(LEG_MAP)
        & neurons["side"].isin(SIDE_MAP)
    )

    motor_rows = neurons.loc[
        motor_mask,
        [
            "_idx",
            "side",
            "body_part_effector",
            "cell_function",
            "cell_function_detailed",
        ],
    ]

    for idx, side, body_part, function, detailed in motor_rows.itertuples(
        index=False, name=None
    ):
        function = clean_text(function)
        detailed = clean_text(detailed)

        # Preserve the naming convention used by brain_to_body.py.
        if function == "jump_escape" and detailed:
            label = f"{detailed},{function}"
        elif function and detailed:
            label = f"{function},{detailed}"
        else:
            label = function or detailed

        if not label:
            continue

        leg = f"{SIDE_MAP[side]}{LEG_MAP[body_part]}"
        key = f"{leg}:{label}"

        motor_groups.setdefault(key, []).append(int(idx))

    # Leg proprioceptors
    sensory_mask = (
        neurons["cell_function"].eq("proprioception")
        & neurons["body_part_sensory"].isin(LEG_MAP)
        & neurons["side"].isin(SIDE_MAP)
    )

    sensory_rows = neurons.loc[
        sensory_mask,
        [
            "_idx",
            "side",
            "body_part_sensory",
            "cell_function_detailed",
        ],
    ]

    for idx, side, body_part, detailed in sensory_rows.itertuples(
        index=False, name=None
    ):
        detailed = clean_text(detailed)

        if detailed and "mechanical_strain" in detailed:
            modality = "strain"
        elif detailed and "direction" in detailed:
            modality = "velocity"
        else:
            modality = "angle"

        leg = f"{SIDE_MAP[side]}{LEG_MAP[body_part]}"
        key = f"{leg}:{modality}"

        sensory_groups.setdefault(key, []).append(int(idx))

    # Photoreceptors
    retina = neurons[
        neurons["cell_class"].eq("photoreceptor_neuron")
        & neurons["side"].isin(SIDE_MAP)
    ]

    for idx, side in retina[["_idx", "side"]].itertuples(
        index=False, name=None
    ):
        key = f"{SIDE_MAP[side]}:retina"
        sensory_groups.setdefault(key, []).append(int(idx))

    # Olfactory receptor neurons
    olfactory = neurons[
        neurons["cell_class"].eq("olfactory_receptor_neuron")
        & neurons["side"].isin(SIDE_MAP)
    ]

    for idx, side in olfactory[["_idx", "side"]].itertuples(
        index=False, name=None
    ):
        key = f"{SIDE_MAP[side]}:olfactory"
        sensory_groups.setdefault(key, []).append(int(idx))

    # Descending neurons
    descending = neurons[
        neurons["super_class"].eq("descending")
    ]

    for idx, cell_type, side in descending[
        ["_idx", "cell_type", "side"]
    ].itertuples(index=False, name=None):
        cell_type = clean_text(cell_type)

        if not cell_type:
            continue

        idx = int(idx)
        dn_by_type.setdefault(cell_type, []).append(idx)

        if side in SIDE_MAP:
            key = f"{SIDE_MAP[side]}:{cell_type}"
            dn_by_side.setdefault(key, []).append(idx)

    return {
        "motor_groups": motor_groups,
        "sensory_groups": sensory_groups,
        "dn_by_type": dn_by_type,
        "dn_by_side": dn_by_side,
    }


def build_connectome(
    metadata_path: Path,
    edges_path: Path,
    output_path: Path,
    batch_size: int,
    force: bool,
):
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Missing metadata: {metadata_path}")

    if not edges_path.is_file():
        raise FileNotFoundError(f"Missing edgelist: {edges_path}")

    if output_path.exists() and not force:
        raise FileExistsError(
            f"{output_path} already exists. "
            "Choose another --output path or pass --force."
        )

    print("[1/5] Loading official BANC v888 metadata...")

    metadata_columns = [
        "banc_888_id",
        "super_class",
        "side",
        "cell_class",
        "cell_function",
        "cell_function_detailed",
        "body_part_sensory",
        "body_part_effector",
        "neurotransmitter_verified",
        "neurotransmitter_predicted",
        "cell_type",
    ]

    metadata = pd.read_feather(
        metadata_path,
        columns=metadata_columns,
    )

    metadata = metadata[
        ~metadata["super_class"].isin(EXCLUDED_CLASSES)
    ].copy()

    neuron_ids = pd.to_numeric(
        metadata["banc_888_id"],
        errors="raise",
    ).to_numpy(dtype=np.int64)

    if len(np.unique(neuron_ids)) != len(neuron_ids):
        raise ValueError("Duplicate banc_888_id values in metadata.")

    # Stable, deterministic indices: sort neurons by their official ID.
    order = np.argsort(neuron_ids, kind="stable")
    metadata = metadata.iloc[order].reset_index(drop=True)
    neuron_ids = neuron_ids[order]

    num_neurons = len(neuron_ids)
    metadata["_idx"] = np.arange(num_neurons, dtype=np.int64)

    print(f"       Active neurons: {num_neurons:,}")

    print("[2/5] Building neuron populations...")

    groups = build_groups(metadata)

    motor_count = sum(map(len, groups["motor_groups"].values()))
    sensory_count = sum(map(len, groups["sensory_groups"].values()))
    dn_count = sum(map(len, groups["dn_by_type"].values()))

    retina_left = len(groups["sensory_groups"].get("L:retina", []))
    retina_right = len(groups["sensory_groups"].get("R:retina", []))

    print(f"       Leg motor neurons: {motor_count:,}")
    print(f"       Leg sensory neurons: {sensory_count:,}")
    print(f"       Descending neurons: {dn_count:,}")
    print(f"       Retina L/R: {retina_left:,}/{retina_right:,}")

    print("[3/5] Preparing neurotransmitter signs...")

    verified = metadata["neurotransmitter_verified"].tolist()
    predicted = metadata["neurotransmitter_predicted"].tolist()

    nt_signs = np.fromiter(
        (
            neurotransmitter_sign(v if clean_text(v) else p)
            for v, p in zip(verified, predicted)
        ),
        dtype=np.float32,
        count=num_neurons,
    )

    print("[4/5] Reading official v2 edgelist in batches...")

    row_parts = []
    col_parts = []
    value_parts = []

    valid_edges_total = 0
    nonzero_edges_total = 0
    processed_total = 0

    with pa.memory_map(str(edges_path), "r") as source:
        reader = ipc.open_file(source)

        pre_column = reader.schema.get_field_index("pre")
        post_column = reader.schema.get_field_index("post")
        count_column = reader.schema.get_field_index("count")

        if min(pre_column, post_column, count_column) < 0:
            raise ValueError("Edgelist must contain pre, post and count.")

        for batch_number in range(reader.num_record_batches):
            record_batch = reader.get_batch(batch_number)

            for start in range(0, record_batch.num_rows, batch_size):
                piece = record_batch.slice(
                    start,
                    min(batch_size, record_batch.num_rows - start),
                )

                pre = np.asarray(
                    piece.column(pre_column).to_numpy(
                        zero_copy_only=False
                    ),
                    dtype=np.int64,
                )

                post = np.asarray(
                    piece.column(post_column).to_numpy(
                        zero_copy_only=False
                    ),
                    dtype=np.int64,
                )

                counts = np.asarray(
                    piece.column(count_column).to_numpy(
                        zero_copy_only=False
                    ),
                    dtype=np.float32,
                )

                pre_idx = np.searchsorted(neuron_ids, pre)
                post_idx = np.searchsorted(neuron_ids, post)

                safe_pre = np.minimum(pre_idx, num_neurons - 1)
                safe_post = np.minimum(post_idx, num_neurons - 1)

                valid = (
                    (pre_idx < num_neurons)
                    & (post_idx < num_neurons)
                    & (neuron_ids[safe_pre] == pre)
                    & (neuron_ids[safe_post] == post)
                )

                valid_edges_total += int(valid.sum())

                source_idx = pre_idx[valid]
                target_idx = post_idx[valid]

                weights = counts[valid] * nt_signs[source_idx]

                keep = weights != 0

                if np.any(keep):
                    row_parts.append(
                        target_idx[keep].astype(np.int64, copy=False)
                    )
                    col_parts.append(
                        source_idx[keep].astype(np.int64, copy=False)
                    )
                    value_parts.append(
                        weights[keep].astype(np.float32, copy=False)
                    )

                    nonzero_edges_total += int(keep.sum())

                processed_total += piece.num_rows

                if processed_total % 2_000_000 < piece.num_rows:
                    print(f"       Processed {processed_total:,} edges...")

    if not value_parts:
        raise RuntimeError("No non-zero synaptic weights were generated.")

    print(f"       Edges matching selected neurons: {valid_edges_total:,}")
    print(f"       Edges with known signed NT weights: {nonzero_edges_total:,}")

    print("[5/5] Constructing sparse COO matrix...")

    rows = np.concatenate(row_parts)
    columns = np.concatenate(col_parts)
    values = np.concatenate(value_parts)

    indices = torch.from_numpy(
        np.stack((rows, columns), axis=0)
    )

    weights = torch.from_numpy(values)

    W = torch.sparse_coo_tensor(
        indices,
        weights,
        size=(num_neurons, num_neurons),
    ).coalesce()

    payload = {
        "W": W,
        "num_neurons": num_neurons,
        **groups,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = output_path.with_name(
        output_path.name + ".tmp"
    )

    try:
        torch.save(payload, temporary_path)
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()

    print()
    print("==========================================")
    print("BANC v888 CONNECTOME BUILD COMPLETED")
    print("==========================================")
    print(f"Neurons: {num_neurons:,}")
    print(f"Non-zero matrix entries: {W._nnz():,}")
    print(f"Matrix shape: {tuple(W.shape)}")
    print(f"Matrix dtype: {W.dtype}")
    print(f"Output: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Build a PyTorch BANC v888 connectome."
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output .pt file.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=500_000,
        help="Number of edgelist rows processed at a time.",
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow replacing an existing output file.",
    )

    args = parser.parse_args()

    if args.batch_size <= 0:
        parser.error("--batch-size must be positive.")

    build_connectome(
        metadata_path=META_FILE,
        edges_path=EDGES_FILE,
        output_path=args.output.resolve(),
        batch_size=args.batch_size,
        force=args.force,
    )


if __name__ == "__main__":
    main()
