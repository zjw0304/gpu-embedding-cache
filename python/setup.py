import os
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

setup(
    name="gpu_embedding_cache",
    version="0.1.0",
    description="GPU embedding cache with LRU eviction for large-scale inference",
    ext_modules=[
        CUDAExtension(
            name="gpu_cache_ext",
            sources=[
                os.path.join(ROOT_DIR, "python", "torch_binding.cpp"),
                os.path.join(ROOT_DIR, "src", "embedding_cache.cu"),
                os.path.join(ROOT_DIR, "src", "lookup_pipeline.cu"),
                os.path.join(ROOT_DIR, "src", "embedding_cache_api.cu"),
            ],
            include_dirs=[
                os.path.join(ROOT_DIR, "include"),
            ],
            extra_compile_args={
                "cxx": ["-std=c++17", "-O2"],
                "nvcc": [
                    "-std=c++17",
                    "-O2",
                    "--gpu-architecture=sm_90",
                    "--expt-relaxed-constexpr",
                ],
            },
        ),
    ],
    cmdclass={"build_ext": BuildExtension},
    python_requires=">=3.8",
)
