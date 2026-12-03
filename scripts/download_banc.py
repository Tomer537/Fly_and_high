#!/usr/bin/env python3

import subprocess
import sys
from pathlib import Path

script = Path(__file__).with_name("download_banc.sh")

subprocess.run(
    ["bash", str(script), *sys.argv[1:]],
    check=True,
)
