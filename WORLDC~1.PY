"""
╔══════════════════════════════════════════════════════════════╗
║       توقع كأس العالم 2026 - Random Forest + Monte Carlo    ║
║       دليل شامل للمبتدئين                                   ║
╚══════════════════════════════════════════════════════════════╝

المتطلبات - شغّل هذا الأمر أولاً:
    pip install pandas numpy scikit-learn matplotlib requests

البيانات:
    يتم تحميلها تلقائياً من الإنترنت (مباريات دولية من 1872 حتى الآن)
"""

# ==============================================================
# الخطوة 1: استيراد المكتبات
# ==============================================================
# كل مكتبة لها غرض محدد:
# pandas  → لتنظيم البيانات في جداول
# numpy   → للعمليات الرياضية والاحتمالات
# sklearn → لبناء نموذج Random Forest
# matplotlib → لرسم النتائج

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'DejaVu Sans'  # دعم الرسومات
import warnings
warnings.filterwarnings('ignore')

print("✅ تم استيراد المكتبات")


# ==============================================================
# الخطوة 2: تحميل البيانات
# ==============================================================
# نستخدم قاعدة بيانات مفتوحة المصدر تحتوي على كل المباريات الدولية

print("\n📥 جاري تحميل البيانات من الإنترنت...")

url = "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"

try:
    df = pd.read_csv(url)
    df['date'] = pd.to_datetime(df['date'])
    print(f"✅ تم تحميل {len(df):,} مباراة دولية")
    print(f"   الفترة: من {df['date'].min().year} حتى {df['date'].max().year}")
except Exception:
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # بيانات تجريبية (Synthetic) إذا فشل التحميل
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("⚠️  تعذّر الاتصال بالإنترنت - جاري توليد بيانات تجريبية...")
    np.random.seed(0)
    teams = [
        'Spain','France','Brazil','Argentina','England','Germany',
        'Portugal','Netherlands','Italy','Croatia','Belgium','Uruguay',
        'Colombia','Morocco','Japan','South Korea','Iran','Saudi Arabia',
        'Egypt','Senegal','United States','Mexico','Canada','Australia'
    ]
    rows = []
    base_date = pd.Timestamp('2000-01-01')
    for _ in range(8000):
        home, away = np.random.choice(teams, 2, replace=False)
        # منتخبات أقوى تفوز أكثر (مبسط)
        strength = {t: 1600 - 10*i for i,t in enumerate(teams)}
        diff = strength[home] - strength[away]
        prob_home = 1/(1+10**(-diff/400))
        r = np.random.random()
        if r < prob_home * 0.55:
            hs, as_ = np.random.randint(1,4), np.random.randint(0,2)
        elif r < 0.75:
            hs = as_ = np.random.randint(0,3)
        else:
            hs, as_ = np.random.randint(0,2), np.random.randint(1,4)
        rows.append({
            'date': base_date + pd.Timedelta(days=int(_*1.5)),
            'home_team': home, 'away_team': away,
            'home_score': hs, 'away_score': as_, 'neutral': False
        })
    df = pd.DataFrame(rows)
    print(f"✅ تم توليد {len(df):,} مباراة تجريبية")

# نأخذ فقط المباريات من 2000 (الأحدث = أكثر صلة)
df = df[df['date'] >= '2000-01-01'].copy()
df = df.sort_values('date').reset_index(drop=True)
print(f"   بعد التصفية (2000+): {len(df):,} مباراة")


# ==============================================================
# الخطوة 3: حساب Elo Ratings
# ==============================================================
"""
ما هو Elo Rating؟
═════════════════
نظام أُنشئ أصلاً لتقييم لاعبي الشطرنج، والآن يُستخدم في كرة القدم.

المبدأ البسيط:
  • كل منتخب يبدأ بـ 1500 نقطة
  • الفوز على منتخب قوي (elo عالي) = مكسب كبير
  • الفوز على منتخب ضعيف = مكسب صغير
  • الخسارة = خسارة نقاط بنفس المنطق

المعادلة:
  Elo_جديد = Elo_قديم + K × (نتيجة_فعلية - نتيجة_متوقعة)
  حيث K = 32 (معامل التغيير)
"""

def calculate_elo(df, k=32, initial_elo=1500):
    """
    يحسب Elo Rating لكل منتخب بعد كل مباراة ويضيف عمودين:
    home_elo و away_elo (قبل كل مباراة، لمنع Data Leakage)
    """
    elo_ratings = {}  # قاموس: اسم المنتخب → نقاطه الحالية
    home_elos_before = []
    away_elos_before = []

    for _, row in df.iterrows():
        home = row['home_team']
        away = row['away_team']

        # منتخب جديد؟ ابدأ بـ 1500
        if home not in elo_ratings:
            elo_ratings[home] = initial_elo
        if away not in elo_ratings:
            elo_ratings[away] = initial_elo

        home_elo = elo_ratings[home]
        away_elo = elo_ratings[away]

        # سجّل Elo قبل المباراة (مهم جداً: نمنع النموذج من رؤية المستقبل)
        home_elos_before.append(home_elo)
        away_elos_before.append(away_elo)

        # الاحتمال المتوقع للفوز (معادلة Elo)
        exp_home = 1 / (1 + 10 ** ((away_elo - home_elo) / 400))
        exp_away = 1 - exp_home

        # النتيجة الفعلية: 1=فوز، 0.5=تعادل، 0=خسارة
        if row['home_score'] > row['away_score']:
            actual_home, actual_away = 1.0, 0.0
        elif row['home_score'] < row['away_score']:
            actual_home, actual_away = 0.0, 1.0
        else:
            actual_home, actual_away = 0.5, 0.5

        # تحديث Elo
        elo_ratings[home] += k * (actual_home - exp_home)
        elo_ratings[away] += k * (actual_away - exp_away)

    df['home_elo'] = home_elos_before
    df['away_elo'] = away_elos_before

    return df, elo_ratings


print("\n⚙️  جاري حساب Elo Ratings لكل المنتخبات...")
df, current_elos = calculate_elo(df)
print("✅ تم حساب Elo لكل مباراة")

# أعلى 10 منتخبات
top10 = sorted(current_elos.items(), key=lambda x: x[1], reverse=True)[:10]
print("\n🏆 أقوى 10 منتخبات حسب Elo Rating:")
for i, (team, elo) in enumerate(top10, 1):
    print(f"   {i:2}. {team:<25} {elo:.0f}")


# ==============================================================
# الخطوة 4: بناء Features (المتغيرات)
# ==============================================================
"""
الـ Features = المعلومات التي يتعلم منها النموذج

اخترنا 5 متغيرات:
  1. elo_diff    → الفرق في القوة بين المنتخبين
  2. home_elo    → قوة المضيف
  3. away_elo    → قوة الضيف
  4. form_diff   → الفرق في الأداء الأخير
  5. is_neutral  → هل الملعب محايد؟ (مهم في كأس العالم)
"""

def get_recent_form(df_sorted, team, before_date, n=5):
    """
    نسبة الفوز في آخر n مباريات قبل تاريخ معين.
    نتيجة بين 0.0 و 1.0
    """
    past = df_sorted[
        ((df_sorted['home_team'] == team) | (df_sorted['away_team'] == team)) &
        (df_sorted['date'] < before_date)
    ].tail(n)

    if len(past) == 0:
        return 0.5  # لا يوجد تاريخ كافٍ → افتراضي 50%

    score = 0
    for _, m in past.iterrows():
        if m['home_team'] == team:
            if m['home_score'] > m['away_score']:
                score += 1
            elif m['home_score'] == m['away_score']:
                score += 0.5
        else:
            if m['away_score'] > m['home_score']:
                score += 1
            elif m['home_score'] == m['away_score']:
                score += 0.5
    return score / len(past)


print("\n⚙️  جاري بناء Features... (هذا يأخذ دقيقة)")

# نأخذ عينة من البيانات لتسريع التدريب (كل 5 مباريات)
sample = df.iloc[::5].copy()

features_list = []
labels_list = []

for _, row in sample.iterrows():
    home_form = get_recent_form(df, row['home_team'], row['date'])
    away_form = get_recent_form(df, row['away_team'], row['date'])
    is_neutral = 1 if row.get('neutral', False) else 0

    features_list.append({
        'elo_diff':   row['home_elo'] - row['away_elo'],
        'home_elo':   row['home_elo'],
        'away_elo':   row['away_elo'],
        'form_diff':  home_form - away_form,
        'is_neutral': is_neutral
    })

    if row['home_score'] > row['away_score']:
        labels_list.append('home_win')
    elif row['home_score'] < row['away_score']:
        labels_list.append('away_win')
    else:
        labels_list.append('draw')

X = pd.DataFrame(features_list)
y = np.array(labels_list)

print(f"✅ تم بناء {len(X):,} صف من Features")
print(f"   توزيع النتائج:")
unique, counts = np.unique(y, return_counts=True)
for u, c in zip(unique, counts):
    print(f"     {u}: {c:,} ({c/len(y):.1%})")


# ==============================================================
# الخطوة 5: بناء نموذج Random Forest
# ==============================================================
"""
ما هو Random Forest؟
════════════════════
تخيل أنك تسأل 200 خبير مختلف عن نتيجة المباراة:
  • كل خبير رأى بيانات مختلفة (Bootstrap Sampling)
  • كل خبير يقرر بطريقته (Decision Tree)
  • الإجابة النهائية = تصويت الأغلبية

الفائدة: منع Overfitting (الحفظ عوضاً عن التعلم)

الفرق عن XGBoost:
  • Random Forest: الأشجار تعمل بالتوازي، مستقلة
  • XGBoost: كل شجرة تتعلم من أخطاء السابقة (أقوى لكن أبطأ)
"""

# تقسيم البيانات: 80% تدريب، 20% اختبار
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n📊 تقسيم البيانات:")
print(f"   تدريب: {len(X_train):,} مباراة")
print(f"   اختبار: {len(X_test):,} مباراة")

# بناء النموذج
# n_estimators = عدد الأشجار (أكثر = أدق لكن أبطأ)
# max_depth    = عمق كل شجرة (عميق جداً = حفظ، سطحي = تعميم)
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1  # استخدم كل النوى المتاحة
)

print("\n🌲 جاري تدريب النموذج (200 شجرة)...")
model.fit(X_train, y_train)

# تقييم النموذج
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"✅ دقة النموذج على بيانات الاختبار: {acc:.1%}")
print("\n📊 تقرير الأداء التفصيلي:")
print(classification_report(y_test, y_pred, target_names=['تعادل', 'فوز المضيف', 'فوز الضيف']))

# أهمية المتغيرات
print("\n📊 أهمية كل Feature في قرار النموذج:")
fi = sorted(zip(X.columns, model.feature_importances_), key=lambda x: x[1], reverse=True)
for feat, imp in fi:
    bar = '█' * int(imp * 50)
    print(f"   {feat:<15} {imp:.1%}  {bar}")


# ==============================================================
# الخطوة 6: دالة توقع مباراة واحدة
# ==============================================================

def predict_match(home_team, away_team, elo_ratings, neutral=True):
    """
    توقع احتمالات مباراة بين منتخبين.

    المدخلات:
        home_team, away_team: أسماء المنتخبين
        elo_ratings: قاموس بـ Elo الحالي
        neutral: هل الملعب محايد؟

    المخرجات:
        dict بالاحتمالات: {'home_win': X, 'draw': Y, 'away_win': Z}
    """
    home_elo = elo_ratings.get(home_team, 1500)
    away_elo = elo_ratings.get(away_team, 1500)

    features = pd.DataFrame([{
        'elo_diff':   home_elo - away_elo,
        'home_elo':   home_elo,
        'away_elo':   away_elo,
        'form_diff':  0.0,  # نفترض تعادل في الفورم
        'is_neutral': 1 if neutral else 0
    }])

    probs = model.predict_proba(features)[0]
    return dict(zip(model.classes_, probs))


# اختبار سريع
print("\n🔮 اختبار - إسبانيا vs فرنسا:")
result = predict_match('Spain', 'France', current_elos)
for outcome, prob in sorted(result.items(), key=lambda x: x[1], reverse=True):
    print(f"   {outcome}: {prob:.1%}")


# ==============================================================
# الخطوة 7: Monte Carlo Simulation
# ==============================================================
"""
ما هي Monte Carlo Simulation؟
══════════════════════════════
بدلاً من التنبؤ بنتيجة واحدة، نمثّل عدم اليقين:

المثال: إسبانيا vs فرنسا → P(فوز إسبانيا) = 45%
  • لا نقول "إسبانيا ستفوز"
  • نرمي عملة مرجّحة: 45% إسبانيا، 35% تعادل، 20% فرنسا
  • نكرر هذا لكل مباراة في البطولة
  • نلعب 10,000 بطولة كاملة
  • النتيجة: إسبانيا فازت في كم% من البطولات؟

هذا يعطينا توزيع احتمالات واقعي بدلاً من جواب واحد.
"""

# منتخبات كأس العالم 2026 (48 فريق)
world_cup_teams = [
    # أمريكا الشمالية والوسطى
    'United States', 'Mexico', 'Canada', 'Panama', 'Costa Rica', 'Honduras',
    # أمريكا الجنوبية
    'Argentina', 'Brazil', 'Uruguay', 'Colombia', 'Ecuador', 'Venezuela', 'Paraguay', 'Bolivia',
    # أوروبا
    'Spain', 'France', 'England', 'Germany', 'Portugal', 'Netherlands',
    'Belgium', 'Italy', 'Croatia', 'Switzerland', 'Austria', 'Denmark',
    'Serbia', 'Scotland', 'Turkey', 'Poland',
    # أفريقيا
    'Morocco', 'Senegal', 'Nigeria', 'Ivory Coast', 'Egypt', 'South Africa', 'Cameroon', 'Ghana',
    # آسيا
    'Japan', 'South Korea', 'Iran', 'Saudi Arabia', 'Australia', 'Qatar',
    # أوقيانوسيا
    'New Zealand',
    # منتخب إضافي للوصول لـ 48
    'Algeria'
]

# تأكد من وجود كل المنتخبات
for team in world_cup_teams:
    if team not in current_elos:
        current_elos[team] = 1450  # Elo افتراضي للمنتخبات غير الموجودة

print(f"\n⚽ عدد المنتخبات المشاركة: {len(world_cup_teams)}")


def simulate_single_match(team_a, team_b, elo_ratings, knockout=False):
    """
    محاكاة مباراة واحدة بالاحتمالات.
    knockout=True يعني لا تعادل (ركلات ترجيح).
    """
    probs = predict_match(team_a, team_b, elo_ratings, neutral=True)

    if knockout:
        # في الإقصاء: نعيد توزيع احتمال التعادل 50/50
        draw_p = probs.get('draw', 0.0)
        home_p = probs.get('home_win', 0.0) + draw_p * 0.5
        away_p = probs.get('away_win', 0.0) + draw_p * 0.5
        winner = team_a if np.random.random() < home_p else team_b
        return winner
    else:
        # دور المجموعات: ممكن تعادل
        r = np.random.random()
        hw = probs.get('home_win', 0.33)
        dw = probs.get('draw', 0.33)
        if r < hw:
            return team_a, 3, 0    # فوز team_a
        elif r < hw + dw:
            return None, 1, 1      # تعادل
        else:
            return team_b, 0, 3    # فوز team_b


def simulate_tournament(teams, elo_ratings):
    """
    محاكاة بطولة كاملة من البداية حتى البطل.
    """
    teams = list(teams)
    np.random.shuffle(teams)

    # --- دور المجموعات: 8 مجموعات × 6 فرق ---
    groups = [teams[i:i+6] for i in range(0, 48, 6)]
    qualifiers = []

    for group in groups:
        pts = {t: 0 for t in group}
        gd  = {t: 0 for t in group}  # goal difference تقريبي

        for i in range(len(group)):
            for j in range(i+1, len(group)):
                a, b = group[i], group[j]
                result, pa, pb = simulate_single_match(a, b, elo_ratings)
                pts[a] += pa
                pts[b] += pb

        # أفضل 3 فرق تتأهل (مبسط: أول 3)
        ranked = sorted(group, key=lambda t: pts[t], reverse=True)
        qualifiers.extend(ranked[:3])

    # 24 متأهل (8 × 3) → أضف 8 فرق أخرى لتكتمل الـ 32
    # في الواقع: أفضل 8 من المركز الثالث، هنا نبسطها
    qualifiers = qualifiers[:32]

    # --- دور الـ 32 إلى النهائي (إقصاء مباشر) ---
    np.random.shuffle(qualifiers)
    current_round = qualifiers

    while len(current_round) > 1:
        next_round = []
        for i in range(0, len(current_round), 2):
            if i + 1 < len(current_round):
                winner = simulate_single_match(
                    current_round[i], current_round[i+1], elo_ratings, knockout=True
                )
                next_round.append(winner)
        current_round = next_round

    return current_round[0] if current_round else None


# ==============================================================
# الخطوة 8: تشغيل 10,000 محاكاة
# ==============================================================
N = 10000
print(f"\n🎲 تشغيل {N:,} محاكاة للبطولة...")
print("   (هذا قد يأخذ 2-4 دقائق)")

wins = {}
quarter_finals = {}
semi_finals = {}

np.random.seed(42)  # للحصول على نتائج قابلة للتكرار

for sim in range(N):
    if (sim + 1) % 2000 == 0:
        print(f"   {sim+1:,}/{N:,} ✓")

    champion = simulate_tournament(world_cup_teams, current_elos)
    if champion:
        wins[champion] = wins.get(champion, 0) + 1


# ==============================================================
# الخطوة 9: عرض النتائج
# ==============================================================
print("\n" + "═" * 55)
print(f"  🏆  نتائج {N:,} محاكاة - Random Forest Model")
print("═" * 55)

results = sorted(wins.items(), key=lambda x: x[1], reverse=True)
print("\n#   Team                       Titles   Prob")
print("-" * 50)
for rank, (team, count) in enumerate(results[:15], 1):
    pct = count / N
    bar = '#' * int(pct * 100)
    pct_str = str(round(pct * 100, 1)) + "%"
    parts = [str(rank), team.ljust(25), str(count).rjust(6), pct_str.rjust(6), bar]
    print(str(rank) + ". " + "  ".join(parts[1:]))

# حظوظ السعودية
print("\n" + "-" * 50)
saudi_wins = wins.get('Saudi Arabia', 0)
print("Saudi Arabia (المملكة العربية السعودية):")
print("   احتمال الفوز بكأس العالم: " + str(round(saudi_wins/N * 100, 2)) + "%")
if saudi_wins == 0:
    print("   (لم تفز في أي محاكاة من " + str(N) + ")")

# ==============================================================
# الخطوة 10: رسم بياني
# ==============================================================
top_teams = results[:10]
team_names = [t[0] for t in top_teams]
probabilities = [t[1] / N * 100 for t in top_teams]

colors = ['#FFD700', '#C0C0C0', '#CD7F32'] + ['#4C72B0'] * 7

plt.figure(figsize=(12, 6))
bars = plt.barh(team_names[::-1], probabilities[::-1], color=colors[::-1])

for bar, prob in zip(bars, probabilities[::-1]):
    plt.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2,
             str(round(prob, 1)) + '%', va='center', fontsize=10)

plt.xlabel('Win Probability (%)', fontsize=12)
plt.title('World Cup 2026 Prediction - Random Forest\n(Monte Carlo Simulation)', fontsize=14)
plt.tight_layout()
plt.savefig('worldcup_results.png', dpi=150, bbox_inches='tight')
plt.show()
print("\n=== Saved chart: worldcup_results.png ===")

print("\n" + "=" * 55)
print("Done! Try modifying these parameters:")
print("  N = 5000            <- fewer simulations (faster)")
print("  n_estimators=100    <- fewer trees (faster)")
print("  k=50                <- in calculate_elo (faster changes)")
print("=" * 55)
 عدد المحاكاة (أسرع)")
print("  • n_estimators=100  ← أشجار أقل (أسرع)")
print("  • k=50              ← في calculate_elo (تغيير أسرع)")
print("  • استبدل RandomForestClassifier بـ GradientBoostingClassifier")
print("═" * 55)
