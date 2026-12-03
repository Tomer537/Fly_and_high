#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

BASE_URL="https://storage.googleapis.com/lee-lab_brain-and-nerve-cord-fly-connectome/compiled_data/banc_888"
OUT_DIR="data/source_banc_v888"

FORCE=0

if [[ "${1:-}" == "--force" ]]; then
    FORCE=1
fi

if ! command -v curl >/dev/null 2>&1; then
    echo "[ERROR] curl is required."
    exit 1
fi

mkdir -p "$OUT_DIR"

download_file() {
    local filename="$1"
    local destination="$OUT_DIR/$filename"
    local temporary="$destination.part"

    if [[ -s "$destination" && "$FORCE" -eq 0 ]]; then
        echo "[SKIP] Already downloaded: $filename"
        return
    fi

    echo "[DOWNLOAD] $filename"

    rm -f "$temporary"

    curl -fL --retry 3 --retry-delay 2 \
        "$BASE_URL/$filename" \
        -o "$temporary"

    mv "$temporary" "$destination"

    echo "[OK] $destination"
}

download_file "banc_888_meta.feather"
download_file "banc_888_edgelist_simple_v2.feather"

echo
echo "BANC v888 download completed."
echo "Files are stored in: $OUT_DIR"
