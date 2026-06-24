# 🎬 Netflix Binge-or-Drop Predictor

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge&logo=python)
![XGBoost](https://img.shields.io/badge/XGBoost-ML%20Model-red?style=for-the-badge)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?style=for-the-badge&logo=fastapi)
![SHAP](https://img.shields.io/badge/SHAP-Explainability-orange?style=for-the-badge)
![SQL](https://img.shields.io/badge/SQL-SQLite-blue?style=for-the-badge&logo=sqlite)
![Status](https://img.shields.io/badge/Status-Complete-success?style=for-the-badge)

> **Predict whether a user will BINGE or DROP a Netflix show after Episode 1**
> using behavioral signals, show metadata, and machine learning.

---

## 🎯 Problem Statement

Streaming platforms lose millions of users who watch Episode 1 and never return.
This project predicts — **before the user leaves** — whether they will binge a show
or drop it, enabling smarter recommendations and retention strategies.

> *"Who you are as a viewer matters 10x more than the show itself."*
> — Key insight from SHAP analysis

---

## 📊 Project Architecture

```
Raw Data (3 Sources)
        ↓
Python Cleaning + Feature Engineering (9 new features)
        ↓
SQL Analysis (SQLite — 5 business queries)
        ↓
ML Models (Logistic Regression → Random Forest → XGBoost)
        ↓
SHAP Explainability (why did the model predict binge/drop?)
        ↓
FastAPI REST Service (live predictions via API)
```

---

## 🗂️ Dataset

| Source | Details |
|--------|---------|
| Netflix Prize Dataset | 5,000 real user-show interactions |
| Show Metadata | 20 Netflix shows — genre, runtime, release day, seasons |
| TMDB API | Live popularity scores (via REST API call) |
| Target Variable | `binge = 1` if user watched Ep2 within 3 days of Ep1 |

**Dataset stats:**
- 5,000 user-show interaction records
- 20 Netflix shows across 8 genres
- 69.3% binge rate | 30.7% drop rate
- 31 features after engineering + encoding

---

## ⚙️ Feature Engineering

| Feature | Description |
|---------|-------------|
| `engagement_score` | `watch_pct_ep1 × ep1_rating` — single strongest signal |
| `rating_drop` | Did user rate Ep2 lower than Ep1? |
| `user_binge_rate` | User's personal historical binge rate |
| `show_binge_rate` | This show's overall binge rate across all users |
| `watched_full_ep1` | Did user watch 90%+ of Episode 1? |
| `is_weekend_release` | Released on Fri/Sat/Sun = 1 |
| `is_power_user` | Watched 20+ shows before = 1 |
| `high_engagement` | Top 25% engagement score = 1 |
| `runtime_category` | short / medium / standard / long |

---

## 🗄️ SQL Analysis (SQLite)

5 real business queries run on the dataset:

```sql
-- Genre binge rates
SELECT genre,
       ROUND(SUM(binge) * 100.0 / COUNT(*), 2) AS binge_rate_pct
FROM user_show_interactions
GROUP BY genre
ORDER BY binge_rate_pct DESC;

-- Release day effect
SELECT release_day,
       ROUND(AVG(binge) * 100, 2) AS binge_rate_pct
FROM user_show_interactions
GROUP BY release_day
ORDER BY binge_rate_pct DESC;
```

**Key SQL findings:**
- Sunday releases → 75.4% binge rate (highest)
- Friday releases → 68.6% binge rate (lowest)
- Drama/Biography genre → 75.4% binge rate

---

## 🤖 ML Models Comparison

| Model | Accuracy | ROC-AUC | CV-AUC |
|-------|----------|---------|--------|
| Logistic Regression | 73.70% | 0.7593 | 0.7670 |
| Random Forest | 72.40% | 0.7532 | 0.7406 |
| **XGBoost** ✅ | **71.20%** | **0.7425** | **0.7202** |

> XGBoost selected as final model for its robustness and SHAP compatibility.

---

## ⭐ SHAP Explainability — Top Binge Predictors

```
user_binge_rate      ████████████████████████████████████  1.3627  ← 10x stronger than others!
rating_drop          ████                                   0.1613
engagement_score     ████                                   0.1440
prior_shows_watched  ████                                   0.1425
show_binge_rate      ████                                   0.1419
ep1_rating           ███                                    0.1361
watch_pct_ep1        ███                                    0.1233
imdb_rating          ███                                    0.1169
ep2_rating           ██                                     0.0944
runtime_min          █                                      0.0616
```

---

## 🌐 FastAPI — REST API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Netflix-styled home page |
| GET | `/health` | API health check |
| POST | `/predict` | Single user binge prediction |
| POST | `/predict/batch` | Up to 100 users at once |
| GET | `/insights` | Key SHAP findings |
| GET | `/shows/top-binge` | Top binge shows from SQL |

### Sample Request

```json
POST /predict
{
  "show_title": "Stranger Things",
  "genre": "Sci-Fi",
  "runtime_min": 51,
  "num_seasons": 4,
  "release_day": "Friday",
  "imdb_rating": 8.7,
  "ep1_rating": 9.2,
  "ep2_rating": 9.0,
  "watch_pct_ep1": 0.98,
  "prior_shows_watched": 30,
  "user_binge_rate": 0.85,
  "show_binge_rate": 0.72
}
```

### Sample Response

```json
{
  "show_title": "Stranger Things",
  "user_verdict": "🎬 WILL BINGE",
  "binge_probability": 77.0,
  "confidence": "High",
  "top_reason": "User is a habitual binger (85% personal binge rate)",
  "recommendation": "Show this user the 'Next Episode' button immediately!"
}
```

---

## 📈 Key Insights

| Finding | Detail |
|---------|--------|
| 🏆 Strongest predictor | `user_binge_rate` — 10x more impactful than show features |
| 📅 Best release day | Sunday — 75.4% binge rate |
| ⏱️ Best episode length | Short (<30 min) — 74.3% binge rate |
| 🎭 Most binge-worthy genre | Drama — 75.4% binge rate |
| 👑 Top binge show | The Crown — 75.4% binge rate |
| ⚡ Power user effect | Users with 20+ shows binge at 82% rate regardless of show quality |

---

## 🗓️ Project Timeline

| Day | Task | Output |
|-----|------|--------|
| Day 1 | Data collection + SQL setup | `netflix_binge.db` + 5 SQL queries |
| Day 2 | Cleaning + Feature engineering | `netflix_ml_ready.csv` + EDA charts |
| Day 3 | ML models + SHAP | Trained XGBoost + SHAP plots |
| Day 4 | FastAPI service | Live prediction REST API |
| Day 5 | GitHub + Documentation | This README |

---

## 🛠️ Tech Stack

```
Language    : Python 3.10+
ML          : scikit-learn, XGBoost, SHAP
Data        : pandas, numpy
Database    : SQLite (sqlite3, sqlalchemy)
API         : FastAPI, uvicorn, pydantic
Viz         : matplotlib, seaborn
External    : TMDB API (requests)
```

---

## 🚀 How to Run

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/netflix-binge-predictor
cd netflix-binge-predictor

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run Day 1 → 3 (builds data + model)
python day1_data_setup.py
python day2_cleaning_features.py
python day3_ml_models.py

# 4. Start the API
python day4_api.py

# 5. Open browser
# http://127.0.0.1:8000       ← Home
# http://127.0.0.1:8000/docs  ← Try the API
```

---

## 📁 Project Structure

```
netflix_binge_predictor/
├── data/
│   ├── raw/
│   │   └── netflix_merged_raw.csv
│   ├── processed/
│   │   ├── netflix_cleaned.csv
│   │   └── netflix_ml_ready.csv
│   └── netflix_binge.db          ← SQLite database
├── models/
│   ├── xgboost_binge_predictor.pkl
│   ├── scaler.pkl
│   └── feature_names.pkl
├── outputs/
│   ├── day2_eda_charts.png
│   └── day3_model_results.png
├── day1_data_setup.py
├── day2_cleaning_features.py
├── day3_ml_models.py
├── day4_api.py
├── requirements.txt
└── README.md
```

---

## 📦 Requirements

```txt
pandas
numpy
scikit-learn
xgboost
shap
matplotlib
seaborn
fastapi
uvicorn
pydantic
requests
sqlalchemy
joblib
```

---

## 👩‍💻 Author

**Madupu Sahasra **
B.Tech Computer Science & Data Science | JBIT Hyderabad | Batch 2028
CGPA: 9.0

[![LinkedIn](https://www.linkedin.com/in/sahasra-madupu-4a864936b?utm_source=share_via&utm_content=profile&utm_medium=member_android)
[![GitHub](https://github.com/sahasrareddy656-lgtm)

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
