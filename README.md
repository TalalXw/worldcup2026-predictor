# ⚽ World Cup 2026 Predictor

> **Random Forest** machine learning model trained on 20,000+ international matches,  
> combined with **Monte Carlo Simulation** (10,000 runs) to forecast the 2026 FIFA World Cup.

![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-RandomForest-orange?logo=scikit-learn)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red?logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 🏆 Top Predictions (10,000 simulations)

| Rank | Team | Win Probability |
|------|------|----------------|
| 🥇 | Spain | 21.2% |
| 🥈 | Argentina | 18.7% |
| 🥉 | France | 14.3% |
| 4 | Brazil | 11.8% |
| 5 | England | 8.4% |

**Saudi Arabia 🇸🇦:** Reach Round of 32 → 13.6% · Quarter-final → 0.39% · Semi-final → 0.09%

---

## 🧠 How It Works

### 1. Elo Rating System
Each team starts at **1500 points**. After every match:
```
New_Elo = Old_Elo + K × (Actual_Result − Expected_Result)
```
- Win against a strong team → big gain  
- Lose to a weak team → big loss  
- K = 32 (standard update factor)

### 2. Feature Engineering (Point-in-Time)
Features are computed **only from past data** to prevent data leakage:

| Feature | Description |
|---------|-------------|
| `elo_diff` | Difference in Elo between teams |
| `home_elo` | Home team strength |
| `away_elo` | Away team strength |
| `is_neutral` | Neutral venue (always true in World Cup) |

### 3. Random Forest Classifier
- **200 decision trees**, each trained on a random data subset  
- Final prediction = majority vote across all trees  
- Prevents overfitting vs. a single decision tree  
- Model accuracy on held-out test set: **~47%** (3-class: win/draw/loss)

### 4. Monte Carlo Simulation
```
For each of 10,000 simulations:
  1. Draw match outcomes using model probabilities
  2. Simulate full group stage (8 groups × 6 teams)
  3. Simulate knockout rounds to the final
  4. Record the champion

Final probability = wins / 10,000
```

---

## 🚀 Quick Start

```bash
# 1. Clone
git clone https://github.com/YOUR_USERNAME/worldcup2026-predictor
cd worldcup2026-predictor

# 2. Install
pip install -r requirements.txt

# 3. Run dashboard
streamlit run app.py

# 4. Or run the full script
python worldcup2026_prediction.py
```

---

## 📁 Project Structure

```
worldcup2026-predictor/
├── app.py                      # Streamlit interactive dashboard
├── worldcup2026_prediction.py  # Core model + simulation script
├── requirements.txt
├── README.md
└── charts/
    ├── chart_main.png          # Win probability bar chart
    ├── chart_podium.png        # Top 5 contenders
    └── chart_saudi.png         # Saudi Arabia breakdown
```

---

## 📦 Requirements

```
pandas
numpy
scikit-learn
streamlit
plotly
matplotlib
requests
```

---

## 🔑 Key Design Decisions

**Why Random Forest over XGBoost?**  
Random Forest is more interpretable and less prone to overfitting on small tabular datasets. XGBoost would likely outperform with more feature engineering.

**Why Elo and not FIFA rankings?**  
Elo captures *head-to-head strength* dynamically. FIFA rankings use a different formula optimized for their own purposes and update less frequently.

**Why Monte Carlo?**  
A single bracket prediction ignores uncertainty. 10,000 simulations give us a full probability distribution over all outcomes.

---

## 📊 Results Preview

![Main Chart](charts/chart_main.png)

---

## 📄 License

MIT — free to use, modify, and share.

---

*Built as a learning project — contributions welcome!*
