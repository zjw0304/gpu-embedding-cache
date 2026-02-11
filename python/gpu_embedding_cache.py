"""High-level Python wrapper for the GPU embedding cache."""

import torch

try:
    import gpu_cache_ext
except ImportError:
    raise ImportError(
        "gpu_cache_ext not found. Build the extension first:\n"
        "  cd python && pip install -e . "
        "  (or: python setup.py build_ext --inplace)"
    )


class GPUEmbeddingCache:
    """GPU-accelerated embedding cache with LRU eviction.

    Stores a subset of a large embedding table on the GPU and manages
    cache hits, misses, DMA transfers, and eviction transparently.

    Args:
        cpu_table: 2D tensor of shape [num_embeddings, embedding_dim] on CPU.
        cache_capacity: Number of embedding slots to allocate on GPU.
        use_fp16: Use FP16 storage (default: False, uses FP32).
    """

    def __init__(
        self,
        cpu_table: torch.Tensor,
        cache_capacity: int,
        use_fp16: bool = False,
    ):
        if cpu_table.dim() != 2:
            raise ValueError("cpu_table must be 2D [num_embeddings, embedding_dim]")
        if not cpu_table.is_contiguous():
            cpu_table = cpu_table.contiguous()

        expected_dtype = torch.float16 if use_fp16 else torch.float32
        if cpu_table.dtype != expected_dtype:
            cpu_table = cpu_table.to(expected_dtype)

        num_embeddings, embedding_dim = cpu_table.shape
        self._cache = gpu_cache_ext.EmbeddingCache(
            num_embeddings=num_embeddings,
            embedding_dim=embedding_dim,
            cache_capacity=cache_capacity,
            use_fp16=use_fp16,
            cpu_table=cpu_table,
        )
        self._cpu_table = cpu_table  # prevent GC
        self._embedding_dim = embedding_dim
        self._use_fp16 = use_fp16

    def lookup(self, ids: torch.Tensor) -> torch.Tensor:
        """Look up embedding IDs and return a CUDA tensor.

        Args:
            ids: 1D int64 tensor of embedding IDs (CPU or CUDA).

        Returns:
            2D CUDA tensor of shape [len(ids), embedding_dim].
        """
        if ids.dim() != 1:
            raise ValueError("ids must be a 1D tensor")
        ids = ids.to(torch.int64).contiguous()
        return self._cache.lookup(ids)

    def prefetch(self, ids: torch.Tensor) -> None:
        """Prefetch embedding IDs into the cache.

        Args:
            ids: 1D int64 tensor of embedding IDs.
        """
        ids = ids.to(torch.int64).contiguous()
        self._cache.prefetch(ids)

    @property
    def stats(self) -> dict:
        """Current cache statistics."""
        return self._cache.get_stats()

    def reset_stats(self) -> None:
        """Reset cache statistics counters."""
        self._cache.reset_stats()

    @property
    def size(self) -> int:
        """Number of embeddings currently cached."""
        return self._cache.size

    @property
    def capacity(self) -> int:
        """Total cache capacity."""
        return self._cache.capacity

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim
