"""MongoDB persistence for enriched image records.

Enriched image documents follow the same BSON-document convention as the
rest of the pipeline: one document per source item, carrying timestamps and
the ticker symbols needed to join against the CSV price feed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterable, Optional

from .ingestion import IngestedImage
from .processing import ImageAnalysis

logger = logging.getLogger(__name__)


@dataclass
class ImageRecord:
    """BSON-shaped record written to MongoDB."""

    source_url: str
    post_id: str
    subreddit: str
    hdfs_path: str
    title: str
    author: Optional[str]
    created_utc: datetime
    ingested_at: datetime
    tickers: list[str]
    ocr_text: str
    ocr_confidence: Optional[float]
    sentiment: dict[str, float]
    content_label: Optional[str]
    content_scores: dict[str, float]

    def to_document(self) -> dict[str, Any]:
        return {
            "source_url": self.source_url,
            "post_id": self.post_id,
            "subreddit": self.subreddit,
            "hdfs_path": self.hdfs_path,
            "title": self.title,
            "author": self.author,
            "created_utc": self.created_utc,
            "ingested_at": self.ingested_at,
            "tickers": self.tickers,
            "ocr_text": self.ocr_text,
            "ocr_confidence": self.ocr_confidence,
            "sentiment": self.sentiment,
            "content_label": self.content_label,
            "content_scores": self.content_scores,
        }


def build_record(image: IngestedImage, analysis: ImageAnalysis) -> ImageRecord:
    """Combine an ingested image with its analysis into a persistable record."""
    return ImageRecord(
        source_url=image.source_url,
        post_id=image.post_id,
        subreddit=image.subreddit,
        hdfs_path=image.hdfs_path,
        title=image.title,
        author=image.author,
        created_utc=image.created_utc,
        ingested_at=datetime.now(timezone.utc),
        tickers=image.tickers,
        ocr_text=analysis.ocr_text,
        ocr_confidence=analysis.ocr_confidence,
        sentiment=analysis.sentiment.to_dict(),
        content_label=analysis.content_label,
        content_scores=analysis.content_scores,
    )


class MongoImageStore:
    """Upserts :class:`ImageRecord` documents into MongoDB.

    ``collection`` can be injected directly (useful for tests). When omitted,
    the store connects to MongoDB via ``pymongo`` using the provided URI.
    """

    def __init__(
        self,
        uri: str = "mongodb://localhost:27017",
        database: str = "stock_analytics",
        collection: str = "reddit_images",
        client=None,
        mongo_collection=None,
    ) -> None:
        self.uri = uri
        self.database_name = database
        self.collection_name = collection
        self._client = client
        self._collection = mongo_collection

    def _load_collection(self):
        if self._collection is not None:
            return self._collection
        if self._client is None:
            try:
                from pymongo import MongoClient  # type: ignore
            except ImportError as exc:
                raise RuntimeError(
                    "pymongo is required to persist records; install it via "
                    "requirements.txt"
                ) from exc
            self._client = MongoClient(self.uri)
        self._collection = self._client[self.database_name][self.collection_name]
        return self._collection

    def save(self, record: ImageRecord) -> str:
        collection = self._load_collection()
        document = record.to_document()
        result = collection.update_one(
            {"post_id": record.post_id},
            {"$set": document},
            upsert=True,
        )
        if getattr(result, "upserted_id", None) is not None:
            return str(result.upserted_id)
        return record.post_id

    def save_many(self, records: Iterable[ImageRecord]) -> list[str]:
        return [self.save(r) for r in records]
