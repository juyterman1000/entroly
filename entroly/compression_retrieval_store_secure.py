"""All historical compression-store imports refer to the same retired facade."""
from .compression_retrieval_store_safe import (
    CompressionRetrievalStore, StoredCompression, StoredSpan,
    derive_recovery_scope, sanitize_recovery_metadata,
)

__all__ = ["CompressionRetrievalStore", "StoredCompression", "StoredSpan",
           "derive_recovery_scope", "sanitize_recovery_metadata"]
