"""
=======================================================
NETFLIX BINGE-OR-DROP PREDICTOR
Day 4 — FastAPI Prediction Service
by Madupu Sahasra (Cherry) | JBIT Hyderabad | 2027 Batch
=======================================================

Goal: Wrap the trained XGBoost model in a FastAPI
      so anyone can send show/user data and get
      a binge prediction back — like a real product!

HOW TO RUN:
    pip install fastapi uvicorn
    python day4_api.py

Then open browser:
    http://127.0.0.1:8000          ← Welcome page
    http://127.0.0.1:8000/docs     ← Auto API docs (Swagger UI)
"""

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
import joblib
import numpy as np
import pandas as pd
import uvicorn
import os

# -------------------------------------------------------
# LOAD MODEL
# -------------------------------------------------------
print("Loading model...")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model         = joblib.load(os.path.join(BASE_DIR, "models/xgboost_binge_predictor.pkl"))
feature_names = joblib.load(os.path.join(BASE_DIR, "models/feature_names.pkl"))

print("✅ Model loaded successfully!")

# -------------------------------------------------------
# FASTAPI APP
# -------------------------------------------------------
app = FastAPI(
    title="🎬 Netflix Binge-or-Drop Predictor",
    description="""
## Predict whether a user will BINGE or DROP a Netflix show after Episode 1

Built by **Madupu Sahasra (Cherry)** | JBIT Hyderabad | B.Tech CSE 2027

### How it works:
- Send user + show data as JSON
- Get back a binge probability (0-100%)
- Powered by **XGBoost + SHAP** trained on 5,000 user interactions

### Key insight from SHAP analysis:
> *Who you are as a viewer matters 10x more than the show itself!*
""",
    version="1.0.0"
)

# -------------------------------------------------------
# REQUEST / RESPONSE SCHEMAS
# -------------------------------------------------------
class PredictionRequest(BaseModel):
    # Show features
    show_title:           str   = Field(...,  example="Stranger Things")
    genre:                str   = Field(...,  example="Sci-Fi",
                                        description="Adventure/Comedy/Crime/Drama/Fantasy/Romance/Sci-Fi/Thriller")
    runtime_min:          int   = Field(...,  example=51,  ge=10,  le=180)
    num_seasons:          int   = Field(...,  example=4,   ge=1,   le=20)
    release_day:          str   = Field(...,  example="Friday",
                                        description="Monday/Tuesday/Wednesday/Thursday/Friday/Saturday/Sunday")
    imdb_rating:          float = Field(...,  example=8.7, ge=1.0, le=10.0)

    # User behavior features
    ep1_rating:           float = Field(...,  example=9.0, ge=1.0, le=10.0,
                                        description="User's rating for Episode 1")
    ep2_rating:           float = Field(...,  example=8.8, ge=1.0, le=10.0,
                                        description="User's rating for Episode 2 (if watched)")
    watch_pct_ep1:        float = Field(...,  example=0.95, ge=0.0, le=1.0,
                                        description="What fraction of Ep1 did user watch? (0.0 to 1.0)")
    prior_shows_watched:  int   = Field(...,  example=25,  ge=0,   le=200,
                                        description="How many shows has this user watched before?")
    user_binge_rate:      float = Field(...,  example=0.75, ge=0.0, le=1.0,
                                        description="User's historical binge rate (0.0 to 1.0)")
    show_binge_rate:      float = Field(...,  example=0.70, ge=0.0, le=1.0,
                                        description="This show's overall binge rate (0.0 to 1.0)")

class PredictionResponse(BaseModel):
    show_title:         str
    user_verdict:       str
    binge_probability:  float
    confidence:         str
    top_reason:         str
    recommendation:     str

# -------------------------------------------------------
# FEATURE BUILDER
# -------------------------------------------------------
def build_features(req: PredictionRequest) -> pd.DataFrame:
    """Convert request into ML-ready feature vector"""

    # Engineered features
    rating_drop      = req.ep1_rating - req.ep2_rating
    engagement_score = round(req.watch_pct_ep1 * req.ep1_rating, 3)
    is_weekend       = 1 if req.release_day in ['Friday','Saturday','Sunday'] else 0
    high_engagement  = 1 if engagement_score >= 7.5 else 0
    watched_full     = 1 if req.watch_pct_ep1 >= 0.9 else 0
    is_power_user    = 1 if req.prior_shows_watched >= 20 else 0

    # Runtime category
    if req.runtime_min < 30:        rt = 'short'
    elif req.runtime_min < 46:      rt = 'medium'
    elif req.runtime_min < 56:      rt = 'standard'
    else:                           rt = 'long'

    # Base feature dict — all zeros first
    feat = {f: 0 for f in feature_names}

    # Fill numerical features
    feat['runtime_min']          = req.runtime_min
    feat['num_seasons']          = req.num_seasons
    feat['ep1_rating']           = req.ep1_rating
    feat['ep2_rating']           = req.ep2_rating
    feat['watch_pct_ep1']        = req.watch_pct_ep1
    feat['prior_shows_watched']  = req.prior_shows_watched
    feat['imdb_rating']          = req.imdb_rating
    feat['rating_drop']          = rating_drop
    feat['engagement_score']     = engagement_score
    feat['is_weekend_release']   = is_weekend
    feat['user_binge_rate']      = req.user_binge_rate
    feat['show_binge_rate']      = req.show_binge_rate
    feat['high_engagement']      = high_engagement
    feat['watched_full_ep1']     = watched_full
    feat['is_power_user']        = is_power_user

    # One-hot: genre
    genre_col = f"primary_genre_{req.genre}"
    if genre_col in feat:
        feat[genre_col] = 1

    # One-hot: release day
    day_col = f"release_day_{req.release_day}"
    if day_col in feat:
        feat[day_col] = 1

    # One-hot: runtime category
    rt_col = f"runtime_category_{rt}"
    if rt_col in feat:
        feat[rt_col] = 1

    return pd.DataFrame([feat])

# -------------------------------------------------------
# ROUTES
# -------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
def home():
    return """
    <html>
    <head>
        <title>Netflix Binge-or-Drop Predictor</title>
        <style>
            body {
                background: #141414;
                color: white;
                font-family: 'Helvetica Neue', Arial, sans-serif;
                display: flex;
                justify-content: center;
                align-items: center;
                min-height: 100vh;
                margin: 0;
            }
            .container {
                text-align: center;
                max-width: 600px;
                padding: 40px;
            }
            h1 { color: #E50914; font-size: 2.5em; margin-bottom: 10px; }
            p  { color: #aaa; font-size: 1.1em; line-height: 1.6; }
            .badge {
                display: inline-block;
                background: #E50914;
                color: white;
                padding: 6px 16px;
                border-radius: 20px;
                font-size: 0.85em;
                margin: 4px;
            }
            .btn {
                display: inline-block;
                background: #E50914;
                color: white;
                padding: 14px 32px;
                border-radius: 6px;
                text-decoration: none;
                font-size: 1.1em;
                font-weight: bold;
                margin-top: 24px;
                transition: background 0.2s;
            }
            .btn:hover { background: #b81d24; }
            .stats {
                display: flex;
                justify-content: center;
                gap: 40px;
                margin: 30px 0;
            }
            .stat-box { text-align: center; }
            .stat-num { font-size: 2em; color: #E50914; font-weight: bold; }
            .stat-label { color: #888; font-size: 0.85em; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🎬 Netflix Binge-or-Drop</h1>
            <p>Predict whether a user will <strong>binge</strong> or <strong>drop</strong>
               a Netflix show after Episode 1</p>

            <div class="stats">
                <div class="stat-box">
                    <div class="stat-num">0.74</div>
                    <div class="stat-label">ROC-AUC Score</div>
                </div>
                <div class="stat-box">
                    <div class="stat-num">5K</div>
                    <div class="stat-label">Training Records</div>
                </div>
                <div class="stat-box">
                    <div class="stat-num">31</div>
                    <div class="stat-label">Features</div>
                </div>
            </div>

            <div>
                <span class="badge">XGBoost</span>
                <span class="badge">SHAP</span>
                <span class="badge">Python</span>
                <span class="badge">FastAPI</span>
                <span class="badge">SQL</span>
            </div>

            <br>
            <a href="/docs" class="btn">Try the API →</a>

            <p style="margin-top:30px; color:#555; font-size:0.85em;">
                Built by Madupu Sahasra (Cherry) | JBIT Hyderabad | B.Tech CSE 2027
            </p>
        </div>
    </body>
    </html>
    """

@app.get("/health")
def health():
    return {"status": "running", "model": "XGBoost", "version": "1.0.0"}

@app.post("/predict", response_model=PredictionResponse)
def predict(req: PredictionRequest):
    """
    ## Predict Binge or Drop

    Send show metadata + user behavior data,
    get back a binge probability and recommendation.
    """
    try:
        features = build_features(req)
        proba    = model.predict_proba(features)[0][1]
        pct      = round(proba * 100, 1)

        # Verdict
        if pct >= 75:
            verdict     = "🎬 WILL BINGE"
            confidence  = "High"
            rec         = "Show this user the 'Next Episode' button immediately!"
        elif pct >= 50:
            verdict     = "🎬 LIKELY BINGE"
            confidence  = "Medium"
            rec         = "Send a push notification after 2 days to re-engage."
        elif pct >= 30:
            verdict     = "⚠️ AT RISK OF DROPPING"
            confidence  = "Medium"
            rec         = "Show a highlight reel of upcoming episodes to hook them."
        else:
            verdict     = "❌ WILL DROP"
            confidence  = "High"
            rec         = "Recommend a different show based on their taste profile."

        # Top reason based on input
        eng = req.watch_pct_ep1 * req.ep1_rating
        if req.user_binge_rate >= 0.7:
            reason = f"User is a habitual binger ({req.user_binge_rate*100:.0f}% personal binge rate)"
        elif req.user_binge_rate <= 0.3:
            reason = f"User rarely binges ({req.user_binge_rate*100:.0f}% personal binge rate)"
        elif req.ep1_rating >= 8:
            reason = f"Strong Ep1 rating ({req.ep1_rating}/10) signals high interest"
        elif req.watch_pct_ep1 < 0.5:
            reason = f"User only watched {req.watch_pct_ep1*100:.0f}% of Ep1 — low engagement"
        else:
            reason = f"Engagement score of {eng:.1f} suggests moderate interest"

        return PredictionResponse(
            show_title        = req.show_title,
            user_verdict      = verdict,
            binge_probability = pct,
            confidence        = confidence,
            top_reason        = reason,
            recommendation    = rec
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch")
def predict_batch(requests: list[PredictionRequest]):
    """
    ## Batch Predict — multiple users at once

    Send up to 100 user-show pairs,
    get back predictions for all of them.
    """
    if len(requests) > 100:
        raise HTTPException(status_code=400,
                            detail="Max 100 requests per batch")
    results = []
    for req in requests:
        features = build_features(req)
        proba    = model.predict_proba(features)[0][1]
        results.append({
            "show_title":        req.show_title,
            "binge_probability": round(proba * 100, 1),
            "verdict":           "BINGE" if proba > 0.5 else "DROP"
        })
    return {"total": len(results), "predictions": results}


@app.get("/shows/top-binge")
def top_binge_shows():
    """Returns hardcoded top binge shows from our SQL analysis"""
    return {
        "source": "SQL analysis on 5,000 user interactions",
        "top_binge_shows": [
            {"rank": 1, "show": "The Crown",           "genre": "Drama/Biography",  "binge_rate": "75.4%"},
            {"rank": 2, "show": "Never Have I Ever",   "genre": "Romance/Comedy",   "binge_rate": "74.3%"},
            {"rank": 3, "show": "Money Heist",         "genre": "Crime/Thriller",   "binge_rate": "72.8%"},
            {"rank": 4, "show": "Black Mirror",        "genre": "Sci-Fi/Thriller",  "binge_rate": "71.1%"},
            {"rank": 5, "show": "The Umbrella Academy","genre": "Sci-Fi/Action",    "binge_rate": "70.7%"},
        ]
    }

@app.get("/insights")
def key_insights():
    """Key data insights discovered during EDA + SHAP analysis"""
    return {
        "project": "Netflix Binge-or-Drop Predictor",
        "model":   "XGBoost | ROC-AUC: 0.74",
        "insights": [
            "User's personal binge history predicts binge behavior 10x stronger than show features",
            "Sunday releases have 75.4% binge rate vs Friday's 68.6%",
            "Short episodes (<30 min) get binged more than long ones (74% vs 69%)",
            "Drama genre has highest binge rate at 75.4%",
            "Users who watch 90%+ of Ep1 are 2.3x more likely to return for Ep2",
            "Power users (20+ shows watched) binge at 82% rate regardless of show quality"
        ]
    }


# -------------------------------------------------------
# RUN SERVER
# -------------------------------------------------------
if __name__ == "__main__":
    print("\n" + "="*55)
    print("  🎬 NETFLIX BINGE-OR-DROP PREDICTOR API")
    print("="*55)
    print("\n  Open these URLs in your browser:")
    print("  → http://127.0.0.1:8000        (Home page)")
    print("  → http://127.0.0.1:8000/docs   (Try the API)")
    print("\n  Press Ctrl+C to stop the server")
    print("="*55 + "\n")

    uvicorn.run("day4_api:app", host="127.0.0.1", port=8000, reload=True)
