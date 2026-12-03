import importlib
from importlib.metadata import version
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import pyarrow
import torch
import mujoco
import flygym


def main():
    print("=" * 55)
    print("FLY AND HIGH INSTALLATION TEST")
    print("=" * 55)

    print("Python:", sys.version.split()[0])

    packages = [
        "flygym",
        "mujoco",
        "numpy",
        "pandas",
        "pyarrow",
        "torch",
    ]

    for package in packages:
        print(f"{package}: {version(package)}")

    print("\n--- Project imports ---")

    importlib.import_module("main")
    print("[OK] Main project imports")

    print("\n--- MuJoCo physics ---")

    xml = """
    <mujoco>
        <worldbody>
            <body pos="0 0 1">
                <freejoint/>
                <geom type="sphere" size="0.1" mass="1"/>
            </body>
        </worldbody>
    </mujoco>
    """

    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_step(model, data)

    print("[OK] MuJoCo physics step")

    print("\n--- PyTorch device ---")

    if torch.cuda.is_available():
        device = torch.device("cuda")
        print("[OK] CUDA available")
        print("GPU:", torch.cuda.get_device_name(0))
        print("CUDA build:", torch.version.cuda)
    else:
        device = torch.device("cpu")
        print("[INFO] CUDA unavailable; using CPU")

    a = torch.randn((512, 512), device=device)
    b = torch.randn((512, 512), device=device)

    result = a @ b

    if device.type == "cuda":
        torch.cuda.synchronize()

    assert torch.isfinite(result).all().item()

    print("[OK] Dense matrix multiplication")

    print("\n--- Sparse matrix ---")

    indices = torch.tensor(
        [[0, 1], [1, 0]],
        dtype=torch.long,
        device=device,
    )

    values = torch.tensor(
        [2.0, 3.0],
        device=device,
    )

    sparse = torch.sparse_coo_tensor(
        indices,
        values,
        (2, 2),
    ).coalesce()

    csr = sparse.to_sparse_csr()
    vector = torch.ones(2, device=device)

    output = torch.mv(csr, vector)

    if device.type == "cuda":
        torch.cuda.synchronize()

    assert torch.allclose(
        output,
        torch.tensor([2.0, 3.0], device=device),
    )

    print("[OK] Sparse CSR matrix multiplication")

    print("\n==========================================")
    print("ALL INSTALLATION TESTS PASSED")
    print("==========================================")


if __name__ == "__main__":
    main()
