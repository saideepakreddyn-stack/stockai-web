"""
StockAI Web Backend — FastAPI
Models:
  - Vansh180/FinBERT-India-v1  → Indian financial news sentiment
  - thoutam/nse-lstm-model     → NSE price movement prediction (OHLCV + 25 features)
Combined via weighted ensemble for final prediction.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import numpy as np
import time
import logging
import os

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="StockAI API", version="3.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Lazy model loading ────────────────────────────────────────────────────────

_finbert_india = None
_nse_lstm      = None

def get_finbert_india():
    """Load Vansh180/FinBERT-India-v1 — fine-tuned on Indian market headlines."""
    global _finbert_india
    if _finbert_india is None:
        try:
            from transformers import pipeline
            logger.info("Loading FinBERT-India-v1...")
            _finbert_india = pipeline(
                "text-classification",
                model="Vansh180/FinBERT-India-v1",
                truncation=True,
                max_length=512,
            )
            logger.info("FinBERT-India-v1 ready.")
        except Exception as e:
            logger.warning(f"FinBERT-India-v1 unavailable: {e} — using VADER fallback.")
            _finbert_india = "vader"
    return _finbert_india


def get_nse_lstm():
    """
    Load thoutam/nse-lstm-model.
    Input shape: (batch, 5, 25) — 5 days, 25 OHLCV+technical features.
    Output: single float — predicted next-day price change/movement.
    """
    global _nse_lstm
    if _nse_lstm is None:
        try:
            from huggingface_hub import hf_hub_download
            import torch

            logger.info("Loading thoutam/nse-lstm-model...")
            model_path = hf_hub_download(
                repo_id="thoutam/nse-lstm-model",
                filename="nse_lstm_model.pt",
            )

            # Define matching LSTM architecture
            class NSE_LSTM(torch.nn.Module):
                def __init__(self, input_size=25, hidden_size=128, num_layers=2, output_size=1):
                    super().__init__()
                    self.lstm = torch.nn.LSTM(
                        input_size, hidden_size, num_layers,
                        batch_first=True, dropout=0.2
                    )
                    self.fc = torch.nn.Linear(hidden_size, output_size)

                def forward(self, x):
                    out, _ = self.lstm(x)
                    return self.fc(out[:, -1, :])

            model = NSE_LSTM()
            state = torch.load(model_path, map_location="cpu", weights_only=True)
            # handle both raw state_dict and wrapped checkpoints
            if isinstance(state, dict) and "model_state_dict" in state:
                state = state["model_state_dict"]
            model.load_state_dict(state, strict=False)
            model.eval()
            _nse_lstm = model
            logger.info("NSE LSTM model ready.")
        except Exception as e:
            logger.warning(f"NSE LSTM unavailable: {e} — using technical fallback.")
            _nse_lstm = "fallback"
    return _nse_lstm


# ─── Schema ────────────────────────────────────────────────────────────────────

class NewsItem(BaseModel):
    title: str
    content: Optional[str] = ""

class OHLCVDay(BaseModel):
    open:   float
    high:   float
    low:    float
    close:  float
    volume: float
    date:   Optional[str] = ""

class PredictionRequest(BaseModel):
    ticker:  str
    news:    List[NewsItem]
    ohlcv:   List[OHLCVDay]   # At least 5 days for LSTM

class NewsSentiment(BaseModel):
    title:    str
    label:    str
    score:    float
    compound: float

class PredictionResponse(BaseModel):
    ticker:           str
    prediction:       str
    confidence:       float
    sentiment_score:  float
    lstm_signal:      float
    price_trend:      float
    rsi:              float
    volatility:       float
    reasoning:        str
    news_sentiments:  List[NewsSentiment]
    signal_breakdown: dict
    models_used:      List[str]
    processing_ms:    float


# ─── Sentiment (FinBERT-India-v1) ──────────────────────────────────────────────

def run_finbert_india(texts: List[str]) -> List[dict]:
    pipe = get_finbert_india()
    results = []

    if pipe == "vader":
        try:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
            va = SentimentIntensityAnalyzer()
            for t in texts:
                sc = va.polarity_scores(t)
                c = sc["compound"]
                label = "positive" if c > 0.05 else "negative" if c < -0.05 else "neutral"
                results.append({"label": label, "score": abs(c) or 0.5, "compound": c})
        except Exception:
            for _ in texts:
                results.append({"label": "neutral", "score": 0.5, "compound": 0.0})
        return results

    for text in texts:
        try:
            out = pipe(text[:512])
            # pipeline returns [{"label": ..., "score": ...}]
            label = out[0]["label"].lower()
            score = out[0]["score"]
            # map label → compound
            if label == "positive":
                compound = score
            elif label == "negative":
                compound = -score
            else:
                compound = 0.0
            results.append({"label": label, "score": score, "compound": compound})
        except Exception as e:
            logger.error(f"FinBERT-India inference error: {e}")
            results.append({"label": "neutral", "score": 0.5, "compound": 0.0})

    return results


# ─── OHLCV → 25 features ──────────────────────────────────────────────────────

def build_feature_row(day: OHLCVDay, prev_close: float) -> np.ndarray:
    """
    Construct 25 features from a single OHLCV day matching NSE LSTM training format.
    Features: open, high, low, close, volume,
              price_range, price_change, price_change_pct,
              vol_price_ratio, log_return, body_ratio,
              upper_shadow, lower_shadow,
              sma5 (placeholder), sma20 (placeholder),
              ema5 (placeholder), ema20 (placeholder),
              momentum, rsi_proxy, macd_proxy,
              bb_upper, bb_lower, bb_width,
              volume_change, obv_proxy
    """
    o, h, l, c, v = day.open, day.high, day.low, day.close, day.volume
    pc = prev_close if prev_close > 0 else c

    price_range     = h - l
    price_change    = c - pc
    pct_change      = price_change / pc if pc != 0 else 0
    vol_price_ratio = v / c if c != 0 else 0
    log_return      = np.log(c / pc) if pc > 0 and c > 0 else 0
    body            = abs(c - o)
    body_ratio      = body / price_range if price_range > 0 else 0
    upper_shadow    = h - max(c, o)
    lower_shadow    = min(c, o) - l
    # placeholders for MAs (will be filled in window normalisation)
    sma5 = sma20 = ema5 = ema20 = c
    momentum        = pct_change
    rsi_proxy       = 50 + pct_change * 100   # rough
    macd_proxy      = 0.0
    bb_mid          = c
    bb_upper        = c * 1.02
    bb_lower        = c * 0.98
    bb_width        = bb_upper - bb_lower
    vol_change      = 0.0
    obv_proxy       = v * np.sign(price_change)

    return np.array([
        o, h, l, c, v,
        price_range, price_change, pct_change,
        vol_price_ratio, log_return, body_ratio,
        upper_shadow, lower_shadow,
        sma5, sma20, ema5, ema20,
        momentum, rsi_proxy, macd_proxy,
        bb_upper, bb_lower, bb_width,
        vol_change, obv_proxy,
    ], dtype=np.float32)


def build_window_features(days: List[OHLCVDay]) -> np.ndarray:
    """Build (1, 5, 25) tensor from last 5 OHLCV days."""
    window = days[-5:]
    rows = []
    for i, day in enumerate(window):
        prev_close = window[i - 1].close if i > 0 else day.close
        rows.append(build_feature_row(day, prev_close))
    X = np.stack(rows, axis=0)   # (5, 25)

    # Compute SMAs / EMAs over the window
    closes = X[:, 3]
    volumes = X[:, 4]
    sma5  = np.mean(closes)
    sma20 = sma5  # only 5 days available
    for i in range(5):
        X[i, 13] = sma5
        X[i, 14] = sma20
        X[i, 15] = sma5   # ema5 approx
        X[i, 16] = sma20  # ema20 approx
    # MACD proxy
    if len(closes) >= 3:
        X[:, 19] = closes - np.mean(closes[:3])
    # Volume change
    if len(volumes) >= 2:
        vol_avg = np.mean(volumes[:-1])
        X[-1, 23] = (volumes[-1] - vol_avg) / (vol_avg + 1e-9)

    # Min-max normalise each feature column across the 5-day window
    mins = X.min(axis=0, keepdims=True)
    maxs = X.max(axis=0, keepdims=True)
    denom = maxs - mins
    denom[denom == 0] = 1
    X = (X - mins) / denom

    return X[np.newaxis, :, :]  # (1, 5, 25)


def run_nse_lstm(days: List[OHLCVDay]) -> float:
    """Run thoutam/nse-lstm-model. Returns signal in [-1, +1]."""
    model = get_nse_lstm()
    if model == "fallback":
        # Fallback: simple momentum signal
        closes = [d.close for d in days[-5:]]
        if len(closes) < 2:
            return 0.0
        change = (closes[-1] - closes[0]) / closes[0]
        return float(np.tanh(change * 10))

    try:
        import torch
        X = build_window_features(days)          # (1, 5, 25)
        tensor = torch.tensor(X, dtype=torch.float32)
        with torch.no_grad():
            out = model(tensor)                  # (1, 1)
        raw = float(out.squeeze().item())
        return float(np.tanh(raw))               # squash to [-1, +1]
    except Exception as e:
        logger.error(f"LSTM inference error: {e}")
        return 0.0


# ─── Technical helpers ─────────────────────────────────────────────────────────

def compute_rsi(closes: List[float], period: int = 14) -> float:
    if len(closes) < 2:
        return 50.0
    arr = np.array(closes, dtype=float)
    returns = np.diff(arr) / arr[:-1]
    gains  = np.where(returns > 0, returns, 0)
    losses = np.where(returns < 0, -returns, 0)
    n = min(period, len(gains))
    ag = np.mean(gains[-n:]) if n > 0 else 0
    al = np.mean(losses[-n:]) if n > 0 else 0
    rs = ag / al if al > 0 else 100
    return float(100 - 100 / (1 + rs))


def compute_volatility(closes: List[float]) -> float:
    if len(closes) < 2:
        return 0.0
    arr = np.array(closes, dtype=float)
    returns = np.diff(arr) / arr[:-1]
    return float(np.std(returns) * 100)


# ─── Ensemble ─────────────────────────────────────────────────────────────────

def ensemble(sentiment: float, lstm_signal: float, closes: List[float]) -> tuple:
    trend = (closes[-1] - closes[0]) / closes[0] * 100 if len(closes) >= 2 else 0.0
    rsi   = compute_rsi(closes)
    vol   = compute_volatility(closes)

    # Weights: FinBERT-India 40%, NSE-LSTM 40%, Technical 20%
    W_sent = 0.40
    W_lstm = 0.40
    W_tech = 0.20

    rsi_signal = (50 - rsi) / 50
    tech_score = np.tanh(trend / 10) * 0.6 + rsi_signal * 0.4

    combined = (
        sentiment   * W_sent +
        lstm_signal * W_lstm +
        tech_score  * W_tech
    )

    # Confidence based on signal agreement
    bullish = [sentiment > 0.05, lstm_signal > 0.05, trend > 0, rsi < 50]
    agree   = sum(bullish) / len(bullish)
    conf    = 0.50 + abs(combined) * 0.38 + abs(agree - 0.5) * 0.12
    conf    = float(np.clip(conf - min(vol / 10 * 0.05, 0.05), 0.50, 0.96))

    breakdown = {
        "finbert_india_contribution": round(sentiment * W_sent, 4),
        "nse_lstm_contribution":      round(lstm_signal * W_lstm, 4),
        "technical_contribution":     round(tech_score * W_tech, 4),
        "combined_score":             round(float(combined), 4),
        "signal_agreement_pct":       round(agree * 100, 1),
    }

    pfx = lambda v: f"+{v:.2f}%" if v > 0 else f"{v:.2f}%"

    if combined > 0.07:
        prediction = "INCREASE"
        parts = [
            f"FinBERT-India sentiment: {'+' if sentiment>0 else ''}{sentiment:.2f}.",
            f"NSE LSTM signal: {'+' if lstm_signal>0 else ''}{lstm_signal:.2f}.",
        ]
        if trend > 0:  parts.append(f"Price trend: {pfx(trend)}.")
        if rsi < 35:   parts.append("RSI oversold — upside likely.")
        if vol > 3:    parts.append(f"⚠ Volatility {vol:.1f}% — elevated risk.")
        reasoning = " ".join(parts)
    elif combined < -0.07:
        prediction = "DECREASE"
        parts = [
            f"FinBERT-India sentiment: {sentiment:.2f}.",
            f"NSE LSTM signal: {lstm_signal:.2f}.",
        ]
        if trend < 0:  parts.append(f"Price trend: {pfx(trend)}.")
        if rsi > 65:   parts.append("RSI overbought — pullback likely.")
        if vol > 3:    parts.append(f"⚠ Volatility {vol:.1f}% — elevated risk.")
        reasoning = " ".join(parts)
    else:
        prediction = "NEUTRAL"
        conf *= 0.72
        conf = max(conf, 0.50)
        reasoning = (
            f"Mixed signals. FinBERT-India: {sentiment:+.2f}, "
            f"LSTM: {lstm_signal:+.2f}, trend: {pfx(trend)}, RSI: {rsi:.0f}. "
            "No strong directional bias."
        )

    return prediction, round(conf, 3), reasoning, breakdown, round(trend, 2), round(rsi, 1), round(vol, 2)


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {
        "status": "ok",
        "version": "3.0.0",
        "models": ["Vansh180/FinBERT-India-v1", "thoutam/nse-lstm-model"],
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(req: PredictionRequest):
    t0 = time.perf_counter()

    if not req.news:
        raise HTTPException(400, "At least one news article required.")
    if len(req.ohlcv) < 5:
        raise HTTPException(400, "At least 5 days of OHLCV data required for the LSTM model.")

    # 1. FinBERT-India sentiment
    texts      = [f"{n.title}. {n.content}".strip() for n in req.news]
    sentiments = run_finbert_india(texts)
    avg_sent   = float(np.mean([s["compound"] for s in sentiments]))

    # 2. NSE LSTM signal
    lstm_signal = run_nse_lstm(req.ohlcv)

    # 3. Technical + ensemble
    closes = [d.close for d in req.ohlcv]
    prediction, confidence, reasoning, breakdown, trend, rsi, vol = ensemble(
        avg_sent, lstm_signal, closes
    )

    # 4. Track which models actually loaded
    finbert_pipe = get_finbert_india()
    lstm_model   = get_nse_lstm()
    models_used  = []
    models_used.append("Vansh180/FinBERT-India-v1" if finbert_pipe != "vader" else "VADER (fallback)")
    models_used.append("thoutam/nse-lstm-model" if lstm_model != "fallback" else "Technical momentum (LSTM fallback)")

    news_details = [
        NewsSentiment(
            title    = req.news[i].title,
            label    = sentiments[i]["label"],
            score    = round(sentiments[i]["score"], 3),
            compound = round(sentiments[i]["compound"], 3),
        )
        for i in range(len(req.news))
    ]

    return PredictionResponse(
        ticker          = req.ticker.upper(),
        prediction      = prediction,
        confidence      = confidence,
        sentiment_score = round(avg_sent, 3),
        lstm_signal     = round(lstm_signal, 3),
        price_trend     = trend,
        rsi             = rsi,
        volatility      = vol,
        reasoning       = reasoning,
        news_sentiments = news_details,
        signal_breakdown= breakdown,
        models_used     = models_used,
        processing_ms   = round((time.perf_counter() - t0) * 1000, 1),
    )


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)
