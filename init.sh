#!/usr/bin/env bash
set -euo pipefail

echo ">>> Creating conda environment..."
conda create -n gcn_small_graphs python=3.10 -y || { echo "ERROR: Conda env creation failed"; exit 1; }

echo ">>> Activating conda environment..."
# Ensure script works both inside and outside login shells
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate gcn_small_graphs || { echo "ERROR: Conda activation failed"; exit 1; }

echo ">>> Installing PyTorch 2.5.1 + CUDA 12.1..."
pip install torch==2.5.1+cu121 torchvision torchaudio \
  --index-url https://download.pytorch.org/whl/cu121 \
  || { echo 'ERROR: Torch install failed.'; exit 1; }

echo ">>> Verifying PyTorch + CUDA..."
python - << 'EOF' || { echo "ERROR: Torch verification failed"; exit 1; }
import torch
print("Torch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("Torch CUDA version:", torch.version.cuda)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
EOF

echo ">>> Checking nvcc location..."
if which nvcc | grep -q "conda"; then
    echo "ERROR: nvcc points to conda — should use system CUDA!"
    exit 1
else
    echo "OK: nvcc is NOT from conda."
fi

echo ">>> System CUDA version:"
 /usr/local/cuda/bin/nvcc --version || { echo "ERROR: system nvcc not found"; exit 1; }

echo ">>> Installing PyTorch Geometric + scatter/sparse libs..."
pip install pyg-lib \
    torch-scatter torch-sparse torch-cluster torch-spline-conv \
    -f https://data.pyg.org/whl/torch-2.5.1+cu121.html \
    || { echo 'ERROR: PyG dependencies failed.'; exit 1; }

pip install torch-geometric || { echo "ERROR: torch-geometric install failed"; exit 1; }

echo ">>> Verifying PyG installation..."
python - << 'EOF' || { echo "ERROR: PyG verification failed"; exit 1; }
import torch
from torch_geometric.typing import WITH_TORCH_SCATTER, WITH_TORCH_SPARSE
print("Torch:", torch.__version__)
print("Scatter:", WITH_TORCH_SCATTER)
print("Sparse:", WITH_TORCH_SPARSE)
EOF

echo ">>> Building custom CUDA kernel..."
python setup_edge_centric.py clean --all || { echo "ERROR during kernel clean"; exit 1; }
python setup_edge_centric.py install || { echo "ERROR during kernel build/install"; exit 1; }

echo ">>> Testing custom kernel..."
python - << 'EOF' || { echo "ERROR: custom kernel import failed"; exit 1; }
import gcn_custom_kernel
print("gcn kernel loaded OK")
EOF

echo ">>> ALL DONE. Environment setup successful!"


