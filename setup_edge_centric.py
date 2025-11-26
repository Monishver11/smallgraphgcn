# Builds a PyTorch CUDA extension targeting RTX 3060 (Ampere, compute 8.6); update the -gencode flag if using a different GPU.

import os
import torch
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

# --- Environment Setup ---
# Set CUDA home if not already set
if "CUDA_HOME" not in os.environ:
    os.environ["CUDA_HOME"] = "/usr/local/cuda"
    os.environ["PATH"] = "/usr/local/cuda/bin:" + os.environ.get("PATH", "")

# Get PyTorch library directory for linking
torch_lib_dir = torch.utils.cpp_extension.library_paths()[0]

# --- Setup Configuration ---
setup(
    name="gcn_custom_kernel",
    ext_modules=[
        CUDAExtension(
            name="gcn_custom_kernel",
            sources=[
                "kernels/gcn_kernel_edge_centric.cu",
            ],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17"],
                "nvcc": [
                    "-O3",
                    "--use_fast_math",
                    "-std=c++17",
                    # RTX 3060 uses Ampere architecture with compute capability 8.6
                    "-gencode=arch=compute_86,code=sm_86",
                ],
            },
            extra_link_args=[
                # PyTorch libs (libc10.so, libtorch_cuda.so, etc.)
                f"-Wl,-rpath,{torch_lib_dir}",
            ]
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
