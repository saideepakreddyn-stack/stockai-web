# StockAI Web v3.0 — NSE/BSE Stock Predictor

## Models Used
- **Vansh180/FinBERT-India-v1** — Sentiment analysis fine-tuned on Indian financial news headlines
- **thoutam/nse-lstm-model** — LSTM trained on 6.8M NSE records (2004–2025), 25 OHLCV features, 5-day lookback

---

## Project Structure

```
stockai-web/
├── backend/
│   ├── main.py           # FastAPI — loads both HF models, ensemble prediction
│   ├── requirements.txt  # Python deps
│   └── Procfile          # For Railway deployment
└── frontend/
    └── index.html        # Full web UI (no bundler needed)
```

---

## Deploy in 3 Steps

### Step 1 — Deploy Backend on Railway

1. Push the `backend/` folder to a GitHub repo
2. Go to [railway.app](https://railway.app) → New Project → Deploy from GitHub
3. Select your repo, set **root directory** to `backend/`
4. Railway auto-detects Python and runs the `Procfile`
5. Copy your Railway URL (e.g. `https://stockai-xxxx.up.railway.app`)

> **RAM note**: FinBERT-India-v1 + NSE LSTM require ~600MB RAM. Upgrade to Railway's $5 Hobby plan for reliability.  
> **First request** will be slow — models download from HuggingFace and cache. Subsequent requests are fast.

### Step 2 — Update Frontend API URL

In `frontend/index.html`, find this line near the top of the `<script>`:

```js
: 'YOUR_RAILWAY_BACKEND_URL'; // ← replace after deploying backend
```

Replace with your actual Railway URL:

```js
: 'https://stockai-xxxx.up.railway.app';
```

### Step 3 — Deploy Frontend on Vercel

1. Go to [vercel.com](https://vercel.com) → New Project
2. Drag & drop the `frontend/` folder, or connect via GitHub
3. Vercel deploys instantly → you get a `*.vercel.app` URL

---

## Local Development

```bash
# Backend
cd backend
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python main.py
# → running on http://127.0.0.1:8000

# Frontend
# Just open frontend/index.html in a browser
# It auto-connects to localhost:8000 when running locally
```

---

## How the Ensemble Works

```
News Headlines (Indian market)
   └── Vansh180/FinBERT-India-v1 → sentiment score [-1, +1]  (40% weight)

OHLCV (5 days, 25 features)
   └── thoutam/nse-lstm-model → movement signal [-1, +1]      (40% weight)

Technical (RSI-14 + price trend)
   └── rule-based from OHLCV                                   (20% weight)
                          ↓
              Weighted ensemble → INCREASE / DECREASE / NEUTRAL
                          ↓
                  Confidence score + reasoning
```

---

## API

### `GET /health`
```json
{ "status": "ok", "models": ["Vansh180/FinBERT-India-v1", "thoutam/nse-lstm-model"] }
```

### `POST /predict`
```json
{
  "ticker": "TCS",
  "news": [
    { "title": "TCS beats Q3 estimates on strong BFSI demand", "content": "..." }
  ],
  "ohlcv": [
    { "date": "2025-01-06", "open": 3890, "high": 3950, "low": 3870, "close": 3920, "volume": 3500000 },
    { "date": "2025-01-07", "open": 3925, "high": 3990, "low": 3910, "close": 3975, "volume": 4100000 },
    { "date": "2025-01-08", "open": 3980, "high": 4020, "low": 3960, "close": 4005, "volume": 3800000 },
    { "date": "2025-01-09", "open": 4000, "high": 4060, "low": 3985, "close": 4040, "volume": 4500000 },
    { "date": "2025-01-10", "open": 4045, "high": 4100, "low": 4030, "close": 4085, "volume": 5200000 }
  ]
}
```

---

## ⚠️ Disclaimer
For educational/research purposes only. Not financial advice.
