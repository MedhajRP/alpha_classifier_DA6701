"""
Unified pipeline for stock news fetching and sentiment analysis.
Fetches historical stock news (2020-2025) via Google News RSS and assigns sentiment scores using FinBERT.

Usage:
  python src/historical_stock_pipeline.py

This script combines the functionality of `historical_news_fetcher_rss.py` and `sentiment_scorer.py`.
"""

import os
import time
import argparse
import urllib.parse
import pandas as pd
import feedparser
import requests
import torch
from loguru import logger
from datetime import datetime
from dateutil.relativedelta import relativedelta
import random
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification

# ── Configuration ─────────────────────────────────────────────────────────────
START_DATE      = datetime(2020, 1, 1)
END_DATE        = datetime(2025, 12, 31)

# Files
RAW_DATA_FILE   = "historical_stock_news_raw_unified.csv"
FINAL_DATA_FILE = "historical_stock_news_final_unified.csv"
SENTIMENT_CKPT  = "sentiment_checkpoint_unified.csv"

# Sentiment Scorer Config
MODEL_NAME      = "ProsusAI/finbert"
BATCH_SIZE      = 64
CHECKPOINT_EVERY = 2000
MAX_LENGTH      = 512

# Multi-query definitions per ticker to maximize volume
TICKER_QUERIES = {
    'RELIANCE':   ['Reliance Industries', 'RIL stock NSE', 'Reliance Jio'],
    'HDFCBANK':   ['HDFC Bank', 'HDFC Bank NSE India', 'HDFC Bank stock'],
    'INFY':       ['Infosys', 'Infosys NSE', 'INFY stock India', 'Infosys IT India'],
    'BHARTIARTL': ['Bharti Airtel', 'Airtel India', 'Airtel NSE stock', 'Bhartiartl telecom'],
    'HUL':        ['Hindustan Unilever', 'HUL India stock', 'Hindustan Unilever NSE'],
    'M&M':        ['Mahindra Mahindra stock', 'Mahindra automobile India', 'M&M NSE'],
}
# ─────────────────────────────────────────────────────────────────────────────


class HistoricalNewsFetcherRSS:
    def __init__(self):
        self.all_articles = []
        self.max_retries = 3

    def get_historical_news(self, ticker: str, start_date: datetime, end_date: datetime, query_term: str = None) -> list[dict]:
        """Fetch news for a specific ticker within a date range using Google News RSS."""
        current_date = start_date
        search_target = query_term if query_term else ticker
        
        while current_date <= end_date:
            next_month = current_date + relativedelta(months=1)
            
            s_date = current_date.strftime('%Y-%m-%d')
            e_date = next_month.strftime('%Y-%m-%d')
            
            raw_query = f"{search_target} stock after:{s_date} before:{e_date}"
            encoded_query = urllib.parse.quote(raw_query)
            url = f"https://news.google.com/rss/search?q={encoded_query}&hl=en-IN&gl=IN&ceid=IN:en"
            
            # logger.info(f'Fetching {ticker} (Query: {search_target}) for {s_date} to {e_date}')
            
            for attempt in range(self.max_retries):
                try:
                    response = requests.get(url, timeout=30)
                    
                    if response.status_code == 200:
                        feed = feedparser.parse(response.content)
                        count = len(feed.entries)
                        
                        if count > 0:
                            for entry in feed.entries:
                                dt = self.parse_published_date(entry.published)
                                # Strict date filter
                                try:
                                    article_date = datetime.strptime(dt, '%Y-%m-%d')
                                    if article_date < start_date or article_date > end_date:
                                        continue
                                except Exception:
                                    pass
                                self.all_articles.append({
                                    'Ticker': ticker,
                                    'Date': dt,
                                    'Headline': entry.title,
                                    'Link': entry.link,
                                    'Source': entry.source.title if 'source' in entry else 'Google News'
                                })
                        break # Success
                    elif response.status_code == 429:
                        wait = (attempt + 1) * 30
                        logger.warning(f"Rate limited. Waiting {wait}s...")
                        time.sleep(wait)
                    else:
                        time.sleep(5)
                        
                except Exception as e:
                    time.sleep(5)
            
            current_date = next_month
            time.sleep(random.uniform(1, 3))
            
        return self.all_articles

    def parse_published_date(self, date_str):
        try:
            dt = datetime.strptime(date_str, '%a, %d %b %Y %H:%M:%S %Z')
            return dt.strftime('%Y-%m-%d')
        except Exception:
            return date_str

    def load_existing_data(self, filename=RAW_DATA_FILE):
        if os.path.exists(filename):
            try:
                df = pd.read_csv(filename)
                df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
                df = df[(df['Date'] >= START_DATE) & (df['Date'] <= END_DATE)]
                df['Date'] = df['Date'].dt.strftime('%Y-%m-%d')
                self.all_articles = df.to_dict('records')
                logger.info(f"Loaded {len(self.all_articles)} existing articles from {filename}")
            except Exception as e:
                logger.error(f"Failed to load existing data: {e}")


def run_data_fetching(test_limit: int = None):
    """Phase 1: Fetch and amalgamate historical news."""
    logger.info("=== Phase 1: Fetching Historical News ===")
    fetcher = HistoricalNewsFetcherRSS()
    fetcher.load_existing_data(filename=RAW_DATA_FILE)

    seen_keys = set()
    for a in fetcher.all_articles:
        seen_keys.add((a.get('Ticker', ''), str(a.get('Date', '')), str(a.get('Headline', ''))))

    for ticker, queries in TICKER_QUERIES.items():
        ticker_before = sum(1 for a in fetcher.all_articles if a.get('Ticker') == ticker)
        logger.info(f"Checking {ticker}: {ticker_before} existing articles. Running {len(queries)} queries.")

        for qterm in queries:
            scratch = HistoricalNewsFetcherRSS()
            scratch.get_historical_news(ticker, START_DATE, END_DATE, query_term=qterm)

            added = 0
            for a in scratch.all_articles:
                k = (a.get('Ticker', ''), str(a.get('Date', '')), str(a.get('Headline', '')))
                if k not in seen_keys:
                    seen_keys.add(k)
                    fetcher.all_articles.append(a)
                    added += 1
                    
                    if test_limit and len(fetcher.all_articles) >= test_limit:
                        logger.success(f"Test limit of {test_limit} articles reached!")
                        break

            if added > 0:
                logger.info(f"  Query '{qterm}' -> +{added} new articles")

            # Break out of queries loop if limit reached
            if test_limit and len(fetcher.all_articles) >= test_limit:
                break
        
        # Break out of ticker loop if limit reached
        if test_limit and len(fetcher.all_articles) >= test_limit:
            break

        # Incrementally save memory
        df_partial = pd.DataFrame(fetcher.all_articles)
        if not df_partial.empty:
            df_partial.to_csv(RAW_DATA_FILE, index=False)

    # Final cleanup of raw data
    df = pd.DataFrame(fetcher.all_articles)
    if not df.empty:
        df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
        df = df[(df['Date'] >= START_DATE) & (df['Date'] <= END_DATE)]
        df['Date'] = df['Date'].dt.strftime('%Y-%m-%d')
        df.drop_duplicates(subset=['Ticker', 'Date', 'Headline'], inplace=True)
        df.sort_values(['Ticker', 'Date'], inplace=True)
        # In test mode, we might not want to overwrite the real raw file with just 5 rows, 
        # but since we changed the filenames to _unified.csv it's safe for this test run.
        df.to_csv(RAW_DATA_FILE, index=False)
        logger.success(f"Phase 1 Complete. {len(df)} total articles saved to {RAW_DATA_FILE}")
    else:
        logger.warning("No articles fetched!")
    return df


def load_pipeline(device: int):
    logger.info(f"Loading FinBERT model '{MODEL_NAME}' ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    nlp = pipeline(
        "text-classification",
        model=model,
        tokenizer=tokenizer,
        device=device,
        top_k=None,
        function_to_apply="softmax",
        truncation=True,
        max_length=MAX_LENGTH,
    )
    logger.success("Model loaded.")
    return nlp


def scores_from_output(result: list[dict]) -> tuple[float, str]:
    score_map = {d["label"].lower(): d["score"] for d in result}
    pos = score_map.get("positive", 0.0)
    neg = score_map.get("negative", 0.0)
    compound = round(pos - neg, 6)
    label = max(score_map, key=score_map.get)
    return compound, label


def find_resume_point(df: pd.DataFrame) -> int:
    if "Sentiment_Score" not in df.columns:
        return 0
    null_mask = df["Sentiment_Score"].isnull()
    if null_mask.any():
        return int(null_mask.idxmax())
    return len(df)


def run_sentiment_scoring(df: pd.DataFrame = None):
    """Phase 2: Generate sentiment scores using FinBERT."""
    logger.info("=== Phase 2: Sentiment Scoring ===")
    
    if torch.cuda.is_available():
        device = 0
        logger.info(f"GPU detected: {torch.cuda.get_device_name(0)}")
    else:
        device = -1
        logger.warning("No GPU found — using CPU (will be slow)")

    if os.path.exists(SENTIMENT_CKPT):
        logger.info(f"Resuming from checkpoint: {SENTIMENT_CKPT}")
        df = pd.read_csv(SENTIMENT_CKPT)
    elif df is None and os.path.exists(RAW_DATA_FILE):
        df = pd.read_csv(RAW_DATA_FILE)
    elif df is None:
        logger.error("No input data found to score.")
        return

    start_idx = find_resume_point(df)
    total = len(df)
    
    if start_idx == total:
        logger.success("All rows already scored!")
    else:
        nlp = load_pipeline(device)
        headlines = df["Headline"].tolist()
        
        compounds = [None] * total
        labels = [None] * total

        if start_idx > 0:
            compounds[:start_idx] = df["Sentiment_Score"].tolist()[:start_idx]
            labels[:start_idx]    = df["Sentiment_Label"].tolist()[:start_idx]

        logger.info(f"Scoring {total - start_idx} headlines (starting at index {start_idx})")

        for batch_start in range(start_idx, total, BATCH_SIZE):
            batch_end = min(batch_start + BATCH_SIZE, total)
            batch = headlines[batch_start:batch_end]

            results = nlp(batch, batch_size=BATCH_SIZE)

            for i, result in enumerate(results):
                idx = batch_start + i
                comp, lbl = scores_from_output(result)
                compounds[idx] = comp
                labels[idx] = lbl

            rows_done = batch_end
            if rows_done % CHECKPOINT_EVERY < BATCH_SIZE or rows_done == total:
                df["Sentiment_Score"] = compounds
                df["Sentiment_Label"] = labels
                df.to_csv(SENTIMENT_CKPT, index=False)
                logger.info(f"  [{rows_done}/{total}] checkpoint saved.")

        df["Sentiment_Score"] = compounds
        df["Sentiment_Label"] = labels

    df.sort_values(["Ticker", "Date"], inplace=True)
    df.to_csv(FINAL_DATA_FILE, index=False)
    logger.success(f"Phase 2 Complete. {len(df)} rows saved to {FINAL_DATA_FILE}")

    if os.path.exists(SENTIMENT_CKPT):
        os.remove(SENTIMENT_CKPT)

    print("\n=== Average Sentiment_Score per ticker ===")
    print(df.groupby("Ticker")["Sentiment_Score"].mean().round(4).to_string())


def main():
    parser = argparse.ArgumentParser(description="Stock News Pipeline")
    parser.add_argument('--fetch-only', action='store_true', help="Only fetch data, skip sentiment")
    parser.add_argument('--score-only', action='store_true', help="Only run sentiment on existing raw data")
    parser.add_argument('--test-limit', type=int, help="Limit fetch to N articles for testing")
    args = parser.parse_args()

    if args.score_only:
        run_sentiment_scoring()
    elif args.fetch_only:
        run_data_fetching(test_limit=args.test_limit)
    else:
        # Run full pipeline end-to-end
        df_raw = run_data_fetching(test_limit=args.test_limit)
        run_sentiment_scoring(df_raw)


if __name__ == '__main__':
    main()
