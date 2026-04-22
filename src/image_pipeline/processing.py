"""Image analysis stage of the image pipeline.

Runs OCR (Tesseract) to pull text out of chart screenshots and memes, feeds
any extracted text through the existing VADER/TextBlob sentiment pipeline,
and classifies the image itself (meme / chart / infographic / etc.) using a
zero-shot CLIP model from HuggingFace ``transformers``.

All heavy third-party models are imported lazily so the module can be
imported cheaply during tests and orchestration planning.
"""

from __future__ import annotations

import io
import logging
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Optional

logger = logging.getLogger(__name__)


DEFAULT_CONTENT_LABELS: tuple[str, ...] = (
    "stock chart screenshot",
    "financial infographic",
    "internet meme",
    "news article screenshot",
    "social media post screenshot",
    "photograph",
)


@dataclass
class SentimentScores:
    """Sentiment output matching the shape produced by the existing pipeline."""

    vader_compound: float = 0.0
    vader_pos: float = 0.0
    vader_neu: float = 0.0
    vader_neg: float = 0.0
    textblob_polarity: float = 0.0
    textblob_subjectivity: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass
class ImageAnalysis:
    """Enriched record produced for a single image."""

    ocr_text: str = ""
    ocr_confidence: Optional[float] = None
    sentiment: SentimentScores = field(default_factory=SentimentScores)
    content_label: Optional[str] = None
    content_scores: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ocr_text": self.ocr_text,
            "ocr_confidence": self.ocr_confidence,
            "sentiment": self.sentiment.to_dict(),
            "content_label": self.content_label,
            "content_scores": self.content_scores,
        }


class OCRProcessor:
    """Thin wrapper around ``pytesseract`` with a test-friendly seam."""

    def __init__(self, engine=None, lang: str = "eng") -> None:
        self._engine = engine
        self._lang = lang

    def _load_engine(self):
        if self._engine is not None:
            return self._engine
        try:
            import pytesseract  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "pytesseract is required for OCR; install it via requirements.txt"
            ) from exc
        self._engine = pytesseract
        return self._engine

    def extract(self, image_bytes: bytes) -> tuple[str, Optional[float]]:
        try:
            from PIL import Image  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Pillow is required to decode images; install it via requirements.txt"
            ) from exc
        engine = self._load_engine()
        with Image.open(io.BytesIO(image_bytes)) as img:
            img = img.convert("RGB")
            text = engine.image_to_string(img, lang=self._lang) or ""
            confidence: Optional[float] = None
            if hasattr(engine, "image_to_data"):
                try:
                    data = engine.image_to_data(
                        img, lang=self._lang, output_type=getattr(engine, "Output", None).DICT
                        if getattr(engine, "Output", None)
                        else "dict",
                    )
                    confidences = [
                        float(c) for c in data.get("conf", []) if c not in (None, "-1", -1)
                    ]
                    if confidences:
                        confidence = sum(confidences) / len(confidences)
                except Exception as exc:  # pragma: no cover - defensive
                    logger.debug("Could not compute OCR confidence: %s", exc)
            return text.strip(), confidence


class SentimentScorer:
    """Runs VADER and TextBlob over extracted text."""

    def __init__(self, vader_analyzer=None, textblob_cls=None) -> None:
        self._vader = vader_analyzer
        self._textblob_cls = textblob_cls

    def _load_vader(self):
        if self._vader is not None:
            return self._vader
        try:
            from vaderSentiment.vaderSentiment import (  # type: ignore
                SentimentIntensityAnalyzer,
            )
        except ImportError:
            try:
                from nltk.sentiment.vader import (  # type: ignore
                    SentimentIntensityAnalyzer,
                )
            except ImportError as exc:
                raise RuntimeError(
                    "VADER is required for sentiment scoring; install vaderSentiment "
                    "or nltk via requirements.txt"
                ) from exc
        self._vader = SentimentIntensityAnalyzer()
        return self._vader

    def _load_textblob(self):
        if self._textblob_cls is not None:
            return self._textblob_cls
        try:
            from textblob import TextBlob  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "textblob is required for sentiment scoring; install it via requirements.txt"
            ) from exc
        self._textblob_cls = TextBlob
        return self._textblob_cls

    def score(self, text: str) -> SentimentScores:
        if not text:
            return SentimentScores()
        vader = self._load_vader()
        scores = vader.polarity_scores(text)
        textblob_cls = self._load_textblob()
        blob = textblob_cls(text)
        return SentimentScores(
            vader_compound=float(scores.get("compound", 0.0)),
            vader_pos=float(scores.get("pos", 0.0)),
            vader_neu=float(scores.get("neu", 0.0)),
            vader_neg=float(scores.get("neg", 0.0)),
            textblob_polarity=float(blob.sentiment.polarity),
            textblob_subjectivity=float(blob.sentiment.subjectivity),
        )


class ImageClassifier:
    """Zero-shot image classifier backed by HuggingFace CLIP."""

    def __init__(
        self,
        labels: Iterable[str] = DEFAULT_CONTENT_LABELS,
        pipeline=None,
        model_name: str = "openai/clip-vit-base-patch32",
    ) -> None:
        self._labels = list(labels)
        self._pipeline = pipeline
        self._model_name = model_name

    def _load_pipeline(self):
        if self._pipeline is not None:
            return self._pipeline
        try:
            from transformers import pipeline as hf_pipeline  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "transformers is required for image classification; install it via "
                "requirements.txt"
            ) from exc
        self._pipeline = hf_pipeline(
            "zero-shot-image-classification", model=self._model_name
        )
        return self._pipeline

    def classify(self, image_bytes: bytes) -> tuple[Optional[str], dict[str, float]]:
        try:
            from PIL import Image  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Pillow is required to decode images; install it via requirements.txt"
            ) from exc
        pipe = self._load_pipeline()
        with Image.open(io.BytesIO(image_bytes)) as img:
            img = img.convert("RGB")
            results = pipe(img, candidate_labels=self._labels)
        scores = {r["label"]: float(r["score"]) for r in results}
        top_label = max(scores, key=scores.get) if scores else None
        return top_label, scores


class ImagePipeline:
    """Glue that runs OCR, sentiment, and classification over a single image."""

    def __init__(
        self,
        ocr: Optional[OCRProcessor] = None,
        sentiment: Optional[SentimentScorer] = None,
        classifier: Optional[ImageClassifier] = None,
    ) -> None:
        self.ocr = ocr or OCRProcessor()
        self.sentiment = sentiment or SentimentScorer()
        self.classifier = classifier or ImageClassifier()

    def analyze(self, image_bytes: bytes, caption: str = "") -> ImageAnalysis:
        ocr_text, ocr_conf = self.ocr.extract(image_bytes)
        combined_text = "\n".join(part for part in (caption, ocr_text) if part).strip()
        sentiment = self.sentiment.score(combined_text)
        label, scores = self.classifier.classify(image_bytes)
        return ImageAnalysis(
            ocr_text=ocr_text,
            ocr_confidence=ocr_conf,
            sentiment=sentiment,
            content_label=label,
            content_scores=scores,
        )
