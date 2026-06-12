"""
World Cup 2026 Predictor - Streamlit Dashboard
Run with: streamlit run app.py
Install:  pip install streamlit pandas numpy scikit-learn matplotlib plotly requests
"""

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import plotly.graph_objects as go
import plotly.express as px
import warnings
warnings.filterwarnings('ignore')

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="World Cup 2026 Predictor",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0a0a1a; }
    .block-container { padding-top: 1rem; }
    h1 { color: #FFD700; font-size: 2.5rem; text-align: center; }
    h2 { color: #ffffff; }
    h3 { color: #FFD700; }
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        border: 1px solid #FFD700;
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        margin: 0.5rem 0;
    }
    .metric-value { font-size: 2rem; font-weight: bold; color: #FFD700; }
    .metric-label { font-size: 0.85rem; color: #aaa; margin-top: 0.3rem; }
    .stSelectbox label, .stSlider label { color: #FFD700 !important; }
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────
st.markdown("""
<h1>⚽ World Cup 2026 Predictor</h1>
<p style='text-align:center; color:#aaa; font-size:1rem;'>
    Random Forest + Monte Carlo Simulation &nbsp;|&nbsp;
    Trained on 20,000+ international matches
</p>
<hr style='border-color:#FFD700; margin: 1rem 0;'>
""", unsafe_allow_html=True)

# ── Load & train model (cached) ───────────────────────────────
@st.cache_resource(show_spinner="Training model on historical data...")
def load_model():
    url = "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"
    try:
        df = pd.read_csv(url)
        df['date'] = pd.to_datetime(df['date'])
        source = "real"
    except Exception:
        np.random.seed(0)
        teams_list = [
            'Spain','France','Brazil','Argentina','England','Germany',
            'Portugal','Netherlands','Italy','Croatia','Belgium','Uruguay',
            'Colombia','Morocco','Japan','South Korea','Iran','Saudi Arabia',
            'Egypt','Senegal','United States','Mexico','Canada','Australia',
            'Switzerland','Denmark','Poland','Serbia','Turkey','Austria'
        ]
        rows = []
        base = pd.Timestamp('2000-01-01')
        strength = {t: 1650 - 15*i for i, t in enumerate(teams_list)}
        for i in range(10000):
            h, a = np.random.choice(teams_list, 2, replace=False)
            d = strength[h] - strength[a]
            p = 1 / (1 + 10**(-d/400))
            r = np.random.random()
            if r < p * 0.6:
                hs, als = np.random.randint(1,4), np.random.randint(0,2)
            elif r < 0.75:
                s = np.random.randint(0,3); hs = als = s
            else:
                hs, als = np.random.randint(0,2), np.random.randint(1,4)
            rows.append({'date': base + pd.Timedelta(days=int(i*1.2)),
                         'home_team': h, 'away_team': a,
                         'home_score': hs, 'away_score': als, 'neutral': False})
        df = pd.DataFrame(rows)
        source = "synthetic"

    df = df[df['date'] >= '2000-01-01'].sort_values('date').reset_index(drop=True)

    # Elo ratings
    elos = {}
    h_elos, a_elos = [], []
    for _, row in df.iterrows():
        h, a = row['home_team'], row['away_team']
        elos.setdefault(h, 1500); elos.setdefault(a, 1500)
        he, ae = elos[h], elos[a]
        h_elos.append(he); a_elos.append(ae)
        exp_h = 1 / (1 + 10**((ae - he)/400))
        if row['home_score'] > row['away_score']:   act_h = 1.0
        elif row['home_score'] < row['away_score']: act_h = 0.0
        else:                                        act_h = 0.5
        elos[h] += 32 * (act_h - exp_h)
        elos[a] += 32 * ((1-act_h) - (1-exp_h))
    df['home_elo'] = h_elos; df['away_elo'] = a_elos

    # Features
    sample = df.iloc[::5].copy()
    feats, labels = [], []
    for _, row in sample.iterrows():
        feats.append({
            'elo_diff':   row['home_elo'] - row['away_elo'],
            'home_elo':   row['home_elo'],
            'away_elo':   row['away_elo'],
            'is_neutral': 1 if row.get('neutral', False) else 0
        })
        if row['home_score'] > row['away_score']:   labels.append('home_win')
        elif row['home_score'] < row['away_score']: labels.append('away_win')
        else:                                        labels.append('draw')

    X = pd.DataFrame(feats)
    y = np.array(labels)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42, n_jobs=-1)
    model.fit(X_tr, y_tr)
    acc = accuracy_score(y_te, model.predict(X_te))

    return model, elos, acc, source, len(df)


model, elo_ratings, model_acc, data_source, n_matches = load_model()

# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    n_sims = st.slider("Monte Carlo Simulations", 1000, 10000, 5000, 500)
    st.markdown("---")
    st.markdown("### 📊 Model Info")
    st.markdown(f"**Accuracy:** `{model_acc:.1%}`")
    st.markdown(f"**Data:** `{n_matches:,}` matches")
    src_label = "🌐 Real data" if data_source == "real" else "🧪 Synthetic data"
    st.markdown(f"**Source:** {src_label}")
    st.markdown("---")
    st.markdown("### 🔮 Match Predictor")
    all_teams = sorted(elo_ratings.keys())
    team_a = st.selectbox("Team A", all_teams, index=all_teams.index('Spain') if 'Spain' in all_teams else 0)
    team_b = st.selectbox("Team B", all_teams, index=all_teams.index('France') if 'France' in all_teams else 1)

# ── Helper: predict one match ─────────────────────────────────
def predict_match(home, away, knockout=False):
    he = elo_ratings.get(home, 1500)
    ae = elo_ratings.get(away, 1500)
    feat = pd.DataFrame([{'elo_diff': he-ae, 'home_elo': he, 'away_elo': ae, 'is_neutral': 1}])
    probs = dict(zip(model.classes_, model.predict_proba(feat)[0]))
    if knockout:
        dp = probs.get('draw', 0)
        hp = probs.get('home_win', 0) + dp * 0.5
        return home if np.random.random() < hp else away
    return probs

# ── Sidebar match predictor result ───────────────────────────
with st.sidebar:
    if team_a != team_b:
        p = predict_match(team_a, team_b)
        st.markdown(f"**{team_a} vs {team_b}**")
        labels_map = {'home_win': team_a, 'draw': 'Draw', 'away_win': team_b}
        for k, lbl in labels_map.items():
            val = p.get(k, 0)
            st.progress(val, text=f"{lbl}: {val:.0%}")

# ── Monte Carlo ───────────────────────────────────────────────
WC_TEAMS = [
    'United States','Mexico','Canada','Panama','Costa Rica','Honduras',
    'Argentina','Brazil','Uruguay','Colombia','Ecuador','Venezuela','Paraguay','Bolivia',
    'Spain','France','England','Germany','Portugal','Netherlands',
    'Belgium','Italy','Croatia','Switzerland','Austria','Denmark',
    'Serbia','Scotland','Turkey','Poland',
    'Morocco','Senegal','Nigeria','Ivory Coast','Egypt','South Africa','Cameroon','Ghana',
    'Japan','South Korea','Iran','Saudi Arabia','Australia','Qatar',
    'New Zealand','Algeria','Tunisia','Algeria'
]
WC_TEAMS = list(dict.fromkeys(WC_TEAMS))[:48]

for t in WC_TEAMS:
    elo_ratings.setdefault(t, 1450)

@st.cache_data(show_spinner=False)
def run_simulation(n, seed=42):
    np.random.seed(seed)
    wins = {}
    for _ in range(n):
        teams = WC_TEAMS.copy()
        np.random.shuffle(teams)
        groups = [teams[i:i+6] for i in range(0, 48, 6)]
        qualifiers = []
        for grp in groups:
            pts = {t: 0 for t in grp}
            for i in range(len(grp)):
                for j in range(i+1, len(grp)):
                    p = predict_match(grp[i], grp[j])
                    r = np.random.random()
                    hw = p.get('home_win',0.33); dw = p.get('draw',0.33)
                    if r < hw:         pts[grp[i]] += 3
                    elif r < hw+dw:    pts[grp[i]] += 1; pts[grp[j]] += 1
                    else:              pts[grp[j]] += 3
            ranked = sorted(grp, key=lambda t: pts[t], reverse=True)
            qualifiers.extend(ranked[:2])
        np.random.shuffle(qualifiers)
        current = qualifiers[:32]
        while len(current) > 1:
            nxt = []
            for i in range(0, len(current), 2):
                if i+1 < len(current):
                    nxt.append(predict_match(current[i], current[i+1], knockout=True))
            current = nxt
        if current:
            wins[current[0]] = wins.get(current[0], 0) + 1
    return wins

with st.spinner(f"Running {n_sims:,} simulations..."):
    sim_wins = run_simulation(n_sims)

results = sorted(sim_wins.items(), key=lambda x: x[1], reverse=True)
results_df = pd.DataFrame(results, columns=['Team', 'Wins'])
results_df['Probability'] = results_df['Wins'] / n_sims
results_df['Rank'] = range(1, len(results_df)+1)

# ── Top metric cards ──────────────────────────────────────────
st.markdown("### 🏆 Top Contenders")
cols = st.columns(5)
medals = ['🥇','🥈','🥉','4️⃣','5️⃣']
for i, col in enumerate(cols):
    if i < len(results):
        team, wins = results[i]
        pct = wins / n_sims
        col.markdown(f"""
        <div class='metric-card'>
            <div style='font-size:2rem'>{medals[i]}</div>
            <div class='metric-value'>{pct:.1%}</div>
            <div class='metric-label'>{team}</div>
            <div style='color:#888; font-size:0.75rem'>{wins:,} / {n_sims:,} sims</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Charts ────────────────────────────────────────────────────
col1, col2 = st.columns([3, 2])

with col1:
    st.markdown("### 📊 Win Probability — Top 15")
    top15 = results_df.head(15).copy()
    colors = ['#FFD700','#C0C0C0','#CD7F32'] + ['#4C72B0'] * 12

    fig = go.Figure(go.Bar(
        x=top15['Probability'] * 100,
        y=top15['Team'],
        orientation='h',
        marker_color=colors[:len(top15)],
        text=[f"{p:.1f}%" for p in top15['Probability']*100],
        textposition='outside',
        hovertemplate='<b>%{y}</b><br>Probability: %{x:.1f}%<extra></extra>'
    ))
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(10,10,26,0.8)',
        font=dict(color='white', size=12),
        xaxis=dict(title='Win Probability (%)', gridcolor='#333', color='white'),
        yaxis=dict(autorange='reversed', color='white'),
        height=480,
        margin=dict(l=10, r=60, t=10, b=40)
    )
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.markdown("### 🌍 Share by Confederation")
    conf_map = {
        'UEFA': ['Spain','France','England','Germany','Portugal','Netherlands',
                 'Belgium','Italy','Croatia','Switzerland','Austria','Denmark',
                 'Serbia','Scotland','Turkey','Poland'],
        'CONMEBOL': ['Argentina','Brazil','Uruguay','Colombia','Ecuador',
                     'Venezuela','Paraguay','Bolivia'],
        'CONCACAF': ['United States','Mexico','Canada','Panama','Costa Rica','Honduras'],
        'CAF': ['Morocco','Senegal','Nigeria','Ivory Coast','Egypt',
                'South Africa','Cameroon','Ghana','Tunisia','Algeria'],
        'AFC': ['Japan','South Korea','Iran','Saudi Arabia','Australia','Qatar'],
        'OFC': ['New Zealand']
    }
    conf_wins = {}
    for conf, members in conf_map.items():
        conf_wins[conf] = sum(sim_wins.get(t, 0) for t in members)

    fig2 = go.Figure(go.Pie(
        labels=list(conf_wins.keys()),
        values=list(conf_wins.values()),
        hole=0.45,
        marker_colors=['#4C72B0','#DD8452','#55A868','#C44E52','#8172B2','#937860'],
        textinfo='label+percent',
        textfont_size=12
    ))
    fig2.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='white'),
        showlegend=False,
        height=340,
        margin=dict(l=10, r=10, t=10, b=10)
    )
    st.plotly_chart(fig2, use_container_width=True)

    # Saudi Arabia callout
    saudi_prob = sim_wins.get('Saudi Arabia', 0) / n_sims
    st.markdown(f"""
    <div class='metric-card'>
        <div style='font-size:1.5rem'>🇸🇦</div>
        <div class='metric-value'>{saudi_prob:.2%}</div>
        <div class='metric-label'>Saudi Arabia — Win Probability</div>
    </div>
    """, unsafe_allow_html=True)

# ── Full table ────────────────────────────────────────────────
with st.expander("📋 Full Rankings Table"):
    display_df = results_df.copy()
    display_df['Probability'] = display_df['Probability'].map('{:.2%}'.format)
    st.dataframe(display_df, use_container_width=True, hide_index=True)

# ── Footer ────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<p style='text-align:center; color:#555; font-size:0.8rem;'>
    Built with Random Forest + Monte Carlo Simulation &nbsp;·&nbsp;
    Data: international football results (2000–2024) &nbsp;·&nbsp;
    <a href='https://github.com' style='color:#4C72B0'>GitHub</a>
</p>
""", unsafe_allow_html=True)
