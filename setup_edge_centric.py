import os
import torch
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

# --- Environment Setup ---
os.environ["CUDA_HOME"] = "/usr/local/cuda"
os.environ["PATH"] = "/usr/local/cuda/bin:" + os.environ["PATH"]

conda_prefix = os.environ["CONDA_PREFIX"]

# Explicitly set C/C++ compilers to the Conda-provided GCC/G++
os.environ["CC"]  = f"{conda_prefix}/bin/x86_64-conda-linux-gnu-gcc"
os.environ["CXX"] = f"{conda_prefix}/bin/x86_64-conda-linux-gnu-g++"

# Ask PyTorch where its libs are (this is where libc10.so lives)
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
                    "-gencode=arch=compute_89,code=sm_89",
                    f"-ccbin={conda_prefix}/bin/x86_64-conda-linux-gnu-g++",
                ],
            },
            extra_link_args=[
                # Conda libs (libstdc++, etc.)
                f"-Wl,-rpath,{conda_prefix}/lib",
                # **PyTorch libs** (libc10.so, libtorch_cuda.so, etc.)
                f"-Wl,-rpath,{torch_lib_dir}",
            ]
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)