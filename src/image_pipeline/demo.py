"""End-to-end demo of the image pipeline.

Walks through the full flow:

1. Fetch a sample Reddit image post via :class:`RedditImageIngestor`.
2. Download the image and persist its raw bytes to HDFS (or a local
   fallback directory when HDFS is not available).
3. Run OCR to pull any embedded text out of the image.
4. Score that text with VADER/TextBlob, matching the existing sentiment
   pipeline.
5. Classify the image (meme / chart / infographic / ...) with a zero-shot
   CLIP model from HuggingFace.
6. Upsert the enriched record into MongoDB as a BSON document keyed by the
   Reddit post id.

Run with, for example::

    python -m src.image_pipeline.demo \
        --subreddit wallstreetbets \
        --limit 5 \
        --hdfs hdfs://namenode:9000/raw/reddit_images \
        --mongo mongodb://localhost:27017

All credentials (Reddit client id/secret, Mongo URI, HDFS root) are accepted
via environment variables so the same script works in local dev, CI, and
clusters without code changes.
"""

from __future__ import annotations

import argparse
import logging
import os
from typing import Sequence

from .ingestion import HDFSImageWriter, RedditImageIngestor
from .processing import ImagePipeline
from .storage import MongoImageStore, build_record

logger = logging.getLogger("image_pipeline.demo")


DEFAULT_TICKERS = ("AAPL", "TSLA", "GME", "AMC", "NVDA", "SPY", "QQQ", "MSFT")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the image pipeline end to end.")
    parser.add_argument("--subreddit", default="wallstreetbets")
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument(
        "--listing",
        default="hot",
        choices=("hot", "new", "top", "rising"),
        help="Which Reddit listing to pull from.",
    )
    parser.add_argument(
        "--hdfs",
        default=os.environ.get("HDFS_IMAGE_ROOT", "hdfs://localhost:9000/raw/reddit_images"),
    )
    parser.add_argument(
        "--mongo",
        default=os.environ.get("MONGO_URI", "mongodb://localhost:27017"),
    )
    parser.add_argument("--mongo-db", default="stock_analytics")
    parser.add_argument("--mongo-collection", default="reddit_images")
    parser.add_argument(
        "--tickers",
        nargs="*",
        default=list(DEFAULT_TICKERS),
        help="Ticker symbols used to tag posts for later joins on the CSV feed.",
    )
    return parser


def run(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    # 1. Reddit ingestion: authenticate with PRAW and stream posts that carry
    #    an image URL. Raw bytes are written to HDFS via the ingestor.
    ingestor = RedditImageIngestor(
        client_id=os.environ.get("REDDIT_CLIENT_ID"),
        client_secret=os.environ.get("REDDIT_CLIENT_SECRET"),
        user_agent=os.environ.get(
            "REDDIT_USER_AGENT", "big-data-stock-analytics/0.1 (image pipeline demo)"
        ),
        hdfs_writer=HDFSImageWriter(args.hdfs),
        tickers=args.tickers,
    )

    # 2 + 3 + 4 + 5. Analysis pipeline: OCR -> sentiment -> classification.
    pipeline = ImagePipeline()

    # 6. Mongo storage: upsert enriched records keyed by Reddit post id so
    #    re-runs are idempotent.
    store = MongoImageStore(
        uri=args.mongo,
        database=args.mongo_db,
        collection=args.mongo_collection,
    )

    processed = 0
    for image in ingestor.ingest_subreddit(
        args.subreddit, limit=args.limit, listing=args.listing
    ):
        logger.info("Ingested %s -> %s", image.source_url, image.hdfs_path)
        analysis = pipeline.analyze(image.image_bytes, caption=image.title)
        record = build_record(image, analysis)
        record_id = store.save(record)
        logger.info(
            "Saved record %s (label=%s, vader=%.3f)",
            record_id,
            record.content_label,
            record.sentiment.get("vader_compound", 0.0),
        )
        processed += 1

    logger.info("Processed %d image posts from r/%s", processed, args.subreddit)
    return 0


if __name__ == "__main__":  # pragma: no cover - manual entry point
    raise SystemExit(run())
