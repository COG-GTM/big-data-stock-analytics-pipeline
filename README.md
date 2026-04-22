# Big Data Stock Analytics Pipeline

End-to-end big data pipeline using Hadoop, Spark (PySpark), and MongoDB for real-time NLP analytics and sentiment-driven stock price forecasting with SARIMAX and LSTM models.

---

## 🚀 Project Overview

This project demonstrates the design and implementation of a scalable big data architecture capable of:

- Ingesting structured and unstructured data (CSV, APIs)
- Distributed storage using HDFS
- Distributed processing using Apache Spark (PySpark)
- NoSQL persistence using MongoDB
- Real-time streaming analytics using Reddit API
- NLP processing (tokenization, sentiment analysis, summarization)
- Time-series forecasting using SARIMAX and LSTM models
- Dashboard-based visualization and evaluation

The pipeline supports both batch processing and real-time streaming workloads.

---

## 🏗️ Architecture

**Data Sources**
- Stock price CSV files
- Twitter / Reddit API feeds
- Reddit image posts (memes, chart screenshots)

**Ingestion**
- Batch ingestion via PySpark
- Real-time ingestion via Spark streaming

**Storage**
- Hadoop HDFS (raw and processed data)
- MongoDB (enriched datasets)

**Processing**
- Data cleaning, transformation, joins
- Spark SQL analytics
- NLP pipelines
- Image processing pipelines (OCR, classification)

**Analytics**
- Sentiment analysis (VADER / TextBlob)
- Image-based sentiment analysis (OCR + VADER, CLIP classification)
- Forecasting models (SARIMAX, LSTM)
- Dashboard visualization

---

## 🖼️ Image Processing Pipeline

The `src/image_pipeline/` package extends the text and CSV pipelines with
image-aware ingestion and enrichment. It follows the same
raw-in-HDFS / enriched-in-MongoDB pattern used by the rest of the project:
the image bytes are stored in HDFS, while extracted text, sentiment scores,
and content classifications are persisted to MongoDB as BSON documents.

**Stages**

1. **Ingestion (`ingestion.py`)** — Uses `praw` to pull posts from a
   subreddit, filters for image URLs (`i.redd.it`, `imgur`, etc.), and
   writes the raw bytes to HDFS.
2. **Processing (`processing.py`)** — Runs `pytesseract` OCR on each
   image, scores any extracted text with VADER/TextBlob (same scorers used
   by the existing NLP pipeline), and classifies the image with a
   HuggingFace CLIP zero-shot model (meme / chart / infographic / ...).
3. **Storage (`storage.py`)** — Builds an `ImageRecord` that carries the
   HDFS path, extracted text, sentiment scores, classification labels,
   source URL, and timestamp, then upserts it into MongoDB keyed by the
   Reddit post id.

**Integration with existing pipelines**

Each MongoDB image document carries `created_utc` and a `tickers` array
extracted from post titles. Those two fields are the join keys used to
combine image-derived sentiment with:

- the stock price CSV feed (join on `ticker` + `date`), and
- the existing text-based Reddit/Twitter sentiment scores (union into a
  single enriched daily sentiment table before feeding SARIMAX/LSTM).

A runnable end-to-end example lives in `src/image_pipeline/demo.py`.

---

## 🛠️ Tech Stack

- Python
- Apache Spark (PySpark)
- Hadoop HDFS
- MongoDB / PyMongo
- NLP: VADER, TextBlob, HuggingFace
- Image processing: Pillow, Tesseract (via `pytesseract`), HuggingFace CLIP
- Reddit ingestion: `praw`
- Machine Learning: SARIMAX, LSTM (TensorFlow / Keras)
- Visualization: Matplotlib / dashboards

---

## 📂 Repository Structure

---

## 🎓 Academic Use Disclaimer

This repository and its contents were created for **academic and educational purposes only**.  
The project demonstrates concepts in big data architecture, distributed processing, database benchmarking, and predictive analytics.

It is **not intended for production use, financial decision-making, or commercial deployment**.  
Any forecasts, analyses, or results should be interpreted strictly as learning outcomes and technical demonstrations.
