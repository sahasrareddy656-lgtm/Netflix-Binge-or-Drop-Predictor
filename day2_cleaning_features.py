"""
=======================================================
NETFLIX BINGE-OR-DROP PREDICTOR
Day 2 — Data Cleaning & Feature Engineering
by Madupu Sahasra (Cherry) | JBIT Hyderabad | 2027 Batch
=======================================================

Goal: Clean the raw data, engineer smart features,
      and prepare final dataset ready for ML model
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sqlite3
import warnings
import os
warnings.filterwarnings('ignore')

os.makedirs("outputs", exist_ok=True)

print("=" * 55)
print("  NETFLIX BINGE-OR-DROP PREDICTOR — DAY 2")
print("=" * 55)

# -------------------------------------------------------
# STEP 1: LOAD RAW DATA
# -------------------------------------------------------
print("\n📂 STEP 1: Loading raw data...")

df = pd.read_csv("data/raw/netflix_merged_raw.csv")
print(f"   Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
print(f"\n   Columns: {list(df.columns)}")


# -------------------------------------------------------
# STEP 2: DATA QUALITY CHECK
# -------------------------------------------------------
print("\n🔍 STEP 2: Data Quality Check...")

print("\n   Missing Values:")
missing = df.isnull().sum()
print(missing[missing > 0].to_string() if missing.sum() > 0 else "   → No missing values ✅")

print(f"\n   Duplicate Rows: {df.duplicated().sum()}")

print(f"\n   Data Types:")
print(df.dtypes.to_string())

print(f"\n   Basic Stats (numerical):")
print(df.describe().round(2).to_string())


# -------------------------------------------------------
# STEP 3: CLEAN DATA
# -------------------------------------------------------
print("\n🧹 STEP 3: Cleaning Data...")

# 3a. Drop duplicates
before = len(df)
df = df.drop_duplicates()
print(f"   → Duplicates removed: {before - len(df)}")

# 3b. Fix days_to_ep2 outliers
# 999 means user never returned — cap it at 60 days for modeling
df['days_to_ep2'] = df['days_to_ep2'].clip(upper=60)
print(f"   → days_to_ep2 capped at 60 (999=never → 60)")

# 3c. Fix rating bounds
df['ep1_rating'] = df['ep1_rating'].clip(1, 10)
df['ep2_rating'] = df['ep2_rating'].clip(1, 10)
print(f"   → Ratings clipped to valid range [1, 10]")

# 3d. Fix watch percentage
df['watch_pct_ep1'] = df['watch_pct_ep1'].clip(0, 1)
print(f"   → watch_pct_ep1 clipped to [0, 1]")

# 3e. Fill TMDB nulls with median
for col in ['tmdb_popularity', 'tmdb_vote_avg', 'tmdb_vote_count']:
    if col in df.columns:
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val)
        print(f"   → {col} nulls filled with median ({median_val})")

print(f"\n   ✅ Clean dataset shape: {df.shape}")


# -------------------------------------------------------
# STEP 4: FEATURE ENGINEERING (The Secret Sauce 🔑)
# -------------------------------------------------------
print("\n⚙️  STEP 4: Feature Engineering...")

# 4a. Rating Drop — did user rate Ep2 lower than Ep1?
df['rating_drop'] = df['ep1_rating'] - df['ep2_rating']
print("   ✅ rating_drop = ep1_rating - ep2_rating")

# 4b. Engagement Score — combines watch % and ep1 rating
df['engagement_score'] = (df['watch_pct_ep1'] * df['ep1_rating']).round(3)
print("   ✅ engagement_score = watch_pct_ep1 × ep1_rating")

# 4c. Is Weekend Release?
df['is_weekend_release'] = df['release_day'].isin(['Friday', 'Saturday', 'Sunday']).astype(int)
print("   ✅ is_weekend_release = 1 if Fri/Sat/Sun")

# 4d. Episode Length Category
def runtime_category(mins):
    if mins < 30:   return 'short'
    elif mins < 46: return 'medium'
    elif mins < 56: return 'standard'
    else:           return 'long'

df['runtime_category'] = df['runtime_min'].apply(runtime_category)
print("   ✅ runtime_category = short/medium/standard/long")

# 4e. User Loyalty Score — how often does this user binge?
user_binge_rate = df.groupby('user_id')['binge'].mean().reset_index()
user_binge_rate.columns = ['user_id', 'user_binge_rate']
df = df.merge(user_binge_rate, on='user_id', how='left')
print("   ✅ user_binge_rate = personal binge rate per user")

# 4f. Show Popularity Score — how often is this show binged?
show_binge_rate = df.groupby('show_title')['binge'].mean().reset_index()
show_binge_rate.columns = ['show_title', 'show_binge_rate']
df = df.merge(show_binge_rate, on='show_title', how='left')
print("   ✅ show_binge_rate = binge rate per show")

# 4g. High Engagement Flag
df['high_engagement'] = (df['engagement_score'] >= df['engagement_score'].quantile(0.75)).astype(int)
print("   ✅ high_engagement = 1 if engagement in top 25%")

# 4h. Watched Full Episode 1?
df['watched_full_ep1'] = (df['watch_pct_ep1'] >= 0.9).astype(int)
print("   ✅ watched_full_ep1 = 1 if watched 90%+ of Ep1")

# 4i. Power User Flag
df['is_power_user'] = (df['prior_shows_watched'] >= 20).astype(int)
print("   ✅ is_power_user = 1 if watched 20+ shows before")

print(f"\n   Total features now: {df.shape[1]} columns")


# -------------------------------------------------------
# STEP 5: ENCODE CATEGORICAL VARIABLES
# -------------------------------------------------------
print("\n🔢 STEP 5: Encoding Categorical Variables...")

# 5a. Genre — extract primary genre (before the /)
df['primary_genre'] = df['genre'].str.split('/').str[0].str.strip()
print(f"   → Primary genres: {sorted(df['primary_genre'].unique())}")

# 5b. One-hot encode categorical columns
cat_cols = ['primary_genre', 'release_day', 'runtime_category']
df_encoded = pd.get_dummies(df, columns=cat_cols, drop_first=False)
print(f"   → After encoding: {df_encoded.shape[1]} columns")

# 5c. Drop columns not needed for ML
drop_cols = ['user_id', 'show_title', 'genre', 'days_to_ep2']
df_encoded = df_encoded.drop(columns=drop_cols, errors='ignore')
print(f"   → Dropped ID/text columns: {drop_cols}")
print(f"   → Final ML-ready shape: {df_encoded.shape}")


# -------------------------------------------------------
# STEP 6: SAVE PROCESSED DATA
# -------------------------------------------------------
print("\n💾 STEP 6: Saving processed data...")

df.to_csv("data/processed/netflix_cleaned.csv", index=False)
df_encoded.to_csv("data/processed/netflix_ml_ready.csv", index=False)

print("   ✅ data/processed/netflix_cleaned.csv     ← human readable")
print("   ✅ data/processed/netflix_ml_ready.csv    ← ML model input")

# Also update SQLite
conn = sqlite3.connect("data/netflix_binge.db")
df.to_sql("cleaned_data", conn, if_exists="replace", index=False)
conn.close()
print("   ✅ SQLite updated with cleaned_data table")


# -------------------------------------------------------
# STEP 7: EDA CHARTS (4 Key Visuals)
# -------------------------------------------------------
print("\n📊 STEP 7: Generating EDA Charts...")

plt.style.use('dark_background')
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Netflix Binge-or-Drop | Exploratory Data Analysis',
             fontsize=16, fontweight='bold', color='white', y=1.02)

colors_binge = ['#E50914', '#B81D24']  # Netflix red palette

# Chart 1 — Binge Rate by Primary Genre
genre_binge = df.groupby('primary_genre')['binge'].mean().sort_values(ascending=True) * 100
axes[0,0].barh(genre_binge.index, genre_binge.values, color='#E50914', alpha=0.85)
axes[0,0].set_title('Binge Rate by Genre (%)', color='white', fontweight='bold')
axes[0,0].set_xlabel('Binge Rate (%)', color='white')
axes[0,0].tick_params(colors='white')
for i, v in enumerate(genre_binge.values):
    axes[0,0].text(v + 0.3, i, f'{v:.1f}%', va='center', color='white', fontsize=8)

# Chart 2 — Binge Rate by Release Day
day_order = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
day_binge = df.groupby('release_day')['binge'].mean() * 100
day_binge = day_binge.reindex([d for d in day_order if d in day_binge.index])
axes[0,1].bar(day_binge.index, day_binge.values, color='#E50914', alpha=0.85)
axes[0,1].set_title('Binge Rate by Release Day (%)', color='white', fontweight='bold')
axes[0,1].set_ylabel('Binge Rate (%)', color='white')
axes[0,1].tick_params(colors='white', axis='x', rotation=30)
axes[0,1].tick_params(colors='white', axis='y')
for i, v in enumerate(day_binge.values):
    axes[0,1].text(i, v + 0.3, f'{v:.1f}%', ha='center', color='white', fontsize=8)

# Chart 3 — Engagement Score Distribution by Binge/Drop
binged = df[df['binge']==1]['engagement_score']
dropped = df[df['binge']==0]['engagement_score']
axes[1,0].hist(binged,  bins=30, alpha=0.7, color='#E50914', label='Binged')
axes[1,0].hist(dropped, bins=30, alpha=0.7, color='#564d4d', label='Dropped')
axes[1,0].set_title('Engagement Score: Binged vs Dropped', color='white', fontweight='bold')
axes[1,0].set_xlabel('Engagement Score', color='white')
axes[1,0].set_ylabel('Count', color='white')
axes[1,0].tick_params(colors='white')
axes[1,0].legend(facecolor='#1a1a1a', labelcolor='white')

# Chart 4 — Watch % Ep1 vs Binge outcome
axes[1,1].boxplot([
        df[df['binge']==1]['watch_pct_ep1'],
        df[df['binge']==0]['watch_pct_ep1']
    ],
    labels=['Binged', 'Dropped'],
    patch_artist=True,
    boxprops=dict(facecolor='#E50914', color='white'),
    medianprops=dict(color='white', linewidth=2),
    whiskerprops=dict(color='white'),
    capprops=dict(color='white'),
    flierprops=dict(markerfacecolor='#E50914', marker='o')
)
axes[1,1].set_title('Watch % of Ep1: Binged vs Dropped', color='white', fontweight='bold')
axes[1,1].set_ylabel('Watch % of Episode 1', color='white')
axes[1,1].tick_params(colors='white')

plt.tight_layout()
plt.savefig("outputs/day2_eda_charts.png", dpi=150, bbox_inches='tight',
            facecolor='#0d0d0d')
plt.close()
print("   ✅ outputs/day2_eda_charts.png saved")


# -------------------------------------------------------
# STEP 8: FEATURE SUMMARY
# -------------------------------------------------------
print("\n📋 STEP 8: Final Feature Summary for ML...")

ml_df = pd.read_csv("data/processed/netflix_ml_ready.csv")
feature_cols = [c for c in ml_df.columns if c != 'binge']

print(f"\n   Target variable : binge (0=Drop, 1=Binge)")
print(f"   Total features  : {len(feature_cols)}")
print(f"\n   Feature list:")
for i, col in enumerate(feature_cols, 1):
    print(f"   {i:2}. {col}")

print("\n" + "=" * 55)
print("✅ DAY 2 COMPLETE!")
print("=" * 55)
print("""
What's ready:
  ✅ Data cleaned (outliers, nulls, bounds fixed)
  ✅ 9 new smart features engineered
  ✅ Categorical variables encoded
  ✅ ML-ready dataset saved
  ✅ 4 EDA charts saved → outputs/day2_eda_charts.png
  ✅ SQLite updated

Tomorrow (Day 3 — THE BIG ONE):
  → Train Logistic Regression (baseline)
  → Train Random Forest
  → Train XGBoost (main model)
  → Compare all 3 with ROC-AUC scores
  → SHAP values to explain predictions
""")
