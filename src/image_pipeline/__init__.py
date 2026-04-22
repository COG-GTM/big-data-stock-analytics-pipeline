"""Image processing pipeline for the Big Data Stock Analytics project.

This package extends the existing text and CSV pipelines with image-based
ingestion, OCR, classification, and sentiment enrichment. Raw images are
persisted to HDFS while enriched metadata is persisted to MongoDB, matching
the storage pattern used for the rest of the pipeline.
"""

from . import ingestion, processing, storage

__all__ = ["ingestion", "processing", "storage"]
