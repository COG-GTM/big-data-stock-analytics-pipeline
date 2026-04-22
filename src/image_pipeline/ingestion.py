"""Reddit image ingestion.

Downloads image attachments from Reddit posts and persists the raw bytes to
HDFS, mirroring the raw-data storage pattern used by the CSV and text
ingestion stages.

Typical usage::

    from image_pipeline.ingestion import RedditImageIngestor

    ingestor = RedditImageIngestor(
        client_id="...",
        client_secret="...",
        user_agent="stock-analytics/0.1",
        hdfs_root="hdfs://namenode:9000/raw/reddit_images",
    )
    for record in ingestor.ingest_subreddit("wallstreetbets", limit=50):
        print(record["hdfs_path"])
"""

from __future__ import annotations

import hashlib
import logging
import os
import posixpath
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Iterable, Iterator, Optional
from urllib.parse import urlparse

import requests

logger = logging.getLogger(__name__)


IMAGE_HOSTS = (
    "i.redd.it",
    "i.imgur.com",
    "imgur.com",
    "preview.redd.it",
)

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp")


@dataclass
class IngestedImage:
    """A single downloaded image along with its Reddit provenance."""

    post_id: str
    subreddit: str
    title: str
    author: Optional[str]
    source_url: str
    created_utc: datetime
    content_type: str
    image_bytes: bytes
    hdfs_path: str
    tickers: list[str] = field(default_factory=list)

    def to_metadata(self) -> dict:
        return {
            "post_id": self.post_id,
            "subreddit": self.subreddit,
            "title": self.title,
            "author": self.author,
            "source_url": self.source_url,
            "created_utc": self.created_utc.isoformat(),
            "content_type": self.content_type,
            "hdfs_path": self.hdfs_path,
            "tickers": self.tickers,
            "size_bytes": len(self.image_bytes),
        }


def is_image_url(url: str) -> bool:
    """Return True if the URL points at an image we know how to fetch."""
    if not url:
        return False
    parsed = urlparse(url)
    host = parsed.netloc.lower()
    path = parsed.path.lower()
    if any(host.endswith(h) for h in IMAGE_HOSTS):
        return True
    return path.endswith(IMAGE_EXTENSIONS)


def normalize_image_url(url: str) -> str:
    """Normalize Imgur gallery links to direct image URLs where possible."""
    parsed = urlparse(url)
    host = parsed.netloc.lower()
    if host == "imgur.com" and not parsed.path.lower().endswith(IMAGE_EXTENSIONS):
        return f"https://i.imgur.com{parsed.path}.jpg"
    return url


class HDFSImageWriter:
    """Writes raw image bytes to HDFS.

    Uses :mod:`hdfs` (WebHDFS client) when available and falls back to the
    local filesystem so the module is usable in local development, tests,
    and CI without a live Hadoop cluster.
    """

    def __init__(self, root: str, client=None):
        self.root = root.rstrip("/")
        self._client = client

    def _client_or_none(self):
        if self._client is not None:
            return self._client
        try:
            from hdfs import InsecureClient  # type: ignore
        except ImportError:
            return None
        parsed = urlparse(self.root)
        if parsed.scheme not in ("hdfs", "http", "https"):
            return None
        namenode = f"http://{parsed.hostname}:{parsed.port or 9870}"
        self._client = InsecureClient(namenode)
        return self._client

    def write(self, relative_path: str, data: bytes) -> str:
        full_path = posixpath.join(self.root, relative_path.lstrip("/"))
        client = self._client_or_none()
        if client is not None:
            with client.write(full_path, overwrite=True) as writer:
                writer.write(data)
            return full_path
        # Local filesystem fallback for development / CI.
        local_root = urlparse(self.root).path or self.root
        local_path = os.path.join(local_root, relative_path.lstrip("/"))
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        with open(local_path, "wb") as fh:
            fh.write(data)
        return local_path


class RedditImageIngestor:
    """Fetches image posts from Reddit and persists them to HDFS."""

    def __init__(
        self,
        client_id: Optional[str] = None,
        client_secret: Optional[str] = None,
        user_agent: str = "big-data-stock-analytics/0.1",
        hdfs_root: str = "hdfs://localhost:9000/raw/reddit_images",
        hdfs_writer: Optional[HDFSImageWriter] = None,
        reddit_client=None,
        http_session: Optional[requests.Session] = None,
        tickers: Optional[Iterable[str]] = None,
    ) -> None:
        self.client_id = client_id
        self.client_secret = client_secret
        self.user_agent = user_agent
        self.hdfs = hdfs_writer or HDFSImageWriter(hdfs_root)
        self._reddit = reddit_client
        self._http = http_session or requests.Session()
        self._tickers = [t.upper() for t in (tickers or [])]

    def _reddit_client(self):
        if self._reddit is not None:
            return self._reddit
        try:
            import praw  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "praw is required to fetch Reddit posts; install it via requirements.txt"
            ) from exc
        self._reddit = praw.Reddit(
            client_id=self.client_id,
            client_secret=self.client_secret,
            user_agent=self.user_agent,
        )
        return self._reddit

    def _download(self, url: str) -> tuple[bytes, str]:
        response = self._http.get(url, timeout=30)
        response.raise_for_status()
        content_type = response.headers.get("Content-Type", "application/octet-stream")
        return response.content, content_type

    def _extract_tickers(self, text: str) -> list[str]:
        if not self._tickers or not text:
            return []
        upper = text.upper()
        return [t for t in self._tickers if t in upper]

    def ingest_subreddit(
        self, subreddit: str, limit: int = 25, listing: str = "hot"
    ) -> Iterator[IngestedImage]:
        """Yield ingested images from ``subreddit``.

        ``listing`` selects between ``hot``, ``new``, and ``top``.
        """
        reddit = self._reddit_client()
        sub = reddit.subreddit(subreddit)
        fetcher = getattr(sub, listing, sub.hot)
        for post in fetcher(limit=limit):
            url = getattr(post, "url", "")
            if not is_image_url(url):
                logger.debug("Skipping non-image post %s (%s)", post.id, url)
                continue
            direct_url = normalize_image_url(url)
            try:
                image_bytes, content_type = self._download(direct_url)
            except requests.RequestException as exc:
                logger.warning("Failed to download %s: %s", direct_url, exc)
                continue
            digest = hashlib.sha1(image_bytes).hexdigest()
            extension = os.path.splitext(urlparse(direct_url).path)[1] or ".bin"
            relative = f"{subreddit}/{post.id}-{digest}{extension}"
            hdfs_path = self.hdfs.write(relative, image_bytes)
            created = datetime.fromtimestamp(
                getattr(post, "created_utc", 0) or 0, tz=timezone.utc
            )
            title = getattr(post, "title", "") or ""
            yield IngestedImage(
                post_id=post.id,
                subreddit=subreddit,
                title=title,
                author=str(getattr(post, "author", "") or "") or None,
                source_url=direct_url,
                created_utc=created,
                content_type=content_type,
                image_bytes=image_bytes,
                hdfs_path=hdfs_path,
                tickers=self._extract_tickers(title),
            )
