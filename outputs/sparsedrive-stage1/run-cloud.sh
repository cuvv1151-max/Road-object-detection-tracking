#!/usr/bin/env bash
set -euo pipefail

kit="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="${SPARSEDRIVE_DEMO_ROOT:-$PWD/sparsedrive-portfolio}"
commit=e42ea59dd4946238dc65097495a9aa0708121fae
route=AccidentTwoWays_Town12_Route1115_Weather23
archive="$route.tar.gz"
archive_sha=2ebb88739db86ec8c4292f6f6b3a55ae588f670e784650e5a9c34cea15dcff87
model_source=https://huggingface.co/wenchaosun/SparseDriveV2/resolve/main
data_source=https://huggingface.co/datasets/rethinklab/Bench2Drive/resolve/feff54d7b41d5afc81e75ddfd3239daab7c4c795

nvidia-smi
nvcc --version
python -c 'import sys; assert sys.version_info[:2] == (3, 8), "Activate a Python 3.8 environment"'
mkdir -p "$root"
cd "$root"
root="$PWD"
if [[ ! -d upstream/.git ]]; then
    git clone --branch bench2drive https://github.com/swc-17/SparseDriveV2 upstream
fi
cd upstream
git checkout --detach "$commit"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

python -m pip install 'pip==24.3.1' 'setuptools==65.5.1' 'wheel==0.45.1' 'ninja==1.11.1.3'
python -m pip install torch==2.0.1+cu118 torchvision==0.15.2+cu118 --extra-index-url https://download.pytorch.org/whl/cu118
# The PyTorch 2.0 / cu118 wheel index offers MMCV Full 1.7.2.
sed -E 's/^mmcv_full==1\.7\.1$/mmcv-full==1.7.2/' requirement.txt > "$root/requirements-demo.txt"
python -m pip install -r "$root/requirements-demo.txt" 'matplotlib==3.5.2' 'einops==0.7.0' \
    --only-binary=mmcv-full -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.0.0/index.html
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'
max_jobs="${MAX_JOBS:-2}"
(cd projects/mmdet3d_plugin/ops && MAX_JOBS="$max_jobs" python setup.py build_ext --inplace)

fetch() {
    local url="$1" target="$2"
    if [[ ! -s "$target" ]]; then
        curl --fail --location --retry 2 --connect-timeout 15 \
            --output "$target.part" "$url"
        mv "$target.part" "$target"
    fi
}

mkdir -p ckpt data/{infos,kmeans,bench2drive/v1} "$root/downloads"
fetch "$model_source/sparsedrive_small_b2d_stage1.pth" ckpt/sparsedrive_small_b2d_stage1.pth
fetch "$model_source/b2d_infos_val.pkl" data/infos/b2d_infos_val.pkl
for anchor in kmeans_det_900.npy kmeans_map_100.npy; do
    fetch "$model_source/$anchor" "data/kmeans/$anchor"
done
fetch "$data_source/$archive" "$root/downloads/$archive"
printf '%s  %s\n' "$archive_sha" "$root/downloads/$archive" | sha256sum -c -
if [[ ! -d "data/bench2drive/v1/$route/camera" ]]; then
    unpack="$(mktemp -d "$root/route.XXXXXX")"
    tar -xzf "$root/downloads/$archive" -C "$unpack"
    extracted="$(find "$unpack" -type d -name "$route" -print -quit)"
    if [[ ! -d "$extracted/camera" ]]; then
        echo "Could not locate $route/camera inside $archive" >&2
        exit 1
    fi
    mv "$extracted" data/bench2drive/v1/
fi
mkdir -p "$root/results"
python -m pip freeze > "$root/results/pip-freeze.txt"
python "$kit/demo.py" --route "$route" --start-frame "${START_FRAME:-0}" --frames "${FRAMES:-3}" --stride "${STRIDE:-5}" --output "${OUTPUT_DIR:-$root/results}"
