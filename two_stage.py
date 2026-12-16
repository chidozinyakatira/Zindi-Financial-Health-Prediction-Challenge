import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from catboost import CatBoostClassifier, Pool
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder

train_df = pd.read_csv('data/Train.csv')
test_df  = pd.read_csv('data/Test.csv')

# ── Fix: normalize unicode before any encoding ────────────────────────────────
def normalize_str(s):
    if not isinstance(s, str): return s
    return (s.replace('\u2019', "'").replace('\u2018', "'")
             .replace('\u201c', '"').replace('\u201d', '"')
             .replace('\u202f', ' ').strip())

def normalize_df(df):
    df = df.copy()
    for col in df.select_dtypes(include='object').columns:
        df[col] = df[col].map(normalize_str)
    return df

train_df = normalize_df(train_df)
test_df  = normalize_df(test_df)

FULL_MAP = {
    'Yes': 1.0, 'No': 0.0, 'Have now': 1.0,
    "Used to have but don't have now": 0.5, 'Never had': 0.0,
    'Yes, always': 1.0, 'Yes, sometimes': 0.5,
    "Don't know": np.nan, "Don't know or N/A": np.nan,
    "don't know": np.nan, "Don't Know": np.nan,
    "Don?t know / doesn?t apply": np.nan,
    "Don't know (Do not show)": np.nan, "Refused": np.nan,
    "Do not know / N/A": np.nan, '0': np.nan,
}
TRUE_CAT_COLS = {'country', 'owner_sex'}

def enc(series):
    if series.dtype != object:
        return pd.to_numeric(series, errors='coerce')
    return series.map(FULL_MAP)


def make_features(df):
    df = df.copy()

    # Standard ordinal encoding
    for col in df.columns:
        if col in TRUE_CAT_COLS or col in ('ID', 'Target', 'FHI'):
            continue
        if df[col].dtype == object:
            conv = df[col].map(FULL_MAP)
            if df[col].notna().sum() > 0 and conv.notna().sum() / df[col].notna().sum() >= 0.5:
                df[col] = conv

    inc  = pd.to_numeric(df.get('personal_income',   np.nan), errors='coerce')
    exp  = pd.to_numeric(df.get('business_expenses', np.nan), errors='coerce')
    turn = pd.to_numeric(df.get('business_turnover', np.nan), errors='coerce')
    si, se = inc.replace(0, np.nan), exp.replace(0, np.nan)

    df['profit_margin']        = ((inc - exp) / si).clip(-1, 1)
    df['log_income']           = np.log1p(inc.clip(lower=0))
    df['log_expenses']         = np.log1p(exp.clip(lower=0))
    df['income_surplus']       = inc - exp
    df['log_turnover']         = np.log1p(turn.clip(lower=0))
    df['turnover_missing']     = turn.isnull().astype(int)
    df['turnover_to_income']   = (turn / si).clip(0, 50)
    df['turnover_to_expenses'] = (turn / se).clip(0, 50)

    if 'business_age_months' in df.columns:
        bm = pd.to_numeric(df['business_age_months'], errors='coerce')
        df['log_business_age']    = np.log1p(bm.clip(lower=0))
        df['is_established']      = (bm > 60).astype(float)
        df['income_per_biz_year'] = (inc / (bm / 12).replace(0, np.nan)).clip(0, 1e6)

    if 'owner_age' in df.columns:
        age = pd.to_numeric(df['owner_age'], errors='coerce')
        df['owner_age_num']  = age
        df['is_young_owner'] = (age < 30).astype(float)

    df['is_eswatini'] = (df['country'] == 'eswatini').astype(float)
    df['is_lesotho']  = (df['country'] == 'lesotho').astype(float)
    df['is_malawi']   = (df['country'] == 'malawi').astype(float)
    df['is_zimbabwe'] = (df['country'] == 'zimbabwe').astype(float)

    for cols, name in [
        (['has_bank_account','has_loan_account','has_internet_banking','has_debit_card'], 'banking'),
        (['medical_insurance','funeral_insurance','motor_vehicle_insurance','has_insurance'], 'insurance'),
        (['has_savings_account','has_mobile_money'], 'savings'),
    ]:
        av = [c for c in cols if c in df.columns]
        if av:
            n = df[av].apply(lambda s: pd.to_numeric(s, errors='coerce'))
            df[f'{name}_score']      = n.sum(axis=1, min_count=1)
            df[f'{name}_score_norm'] = n.mean(axis=1)

    sc = [c for c in ['banking_score','insurance_score','savings_score'] if c in df.columns]
    if sc:
        df['total_fin_access'] = df[sc].sum(axis=1, min_count=1)

    rc = [c for c in ['has_insurance','has_savings_account','keeps_financial_records',
                       'compliance_income_tax','has_bank_account','motor_vehicle_insurance'] if c in df.columns]
    df['resilience_score'] = df[rc].apply(
        lambda s: pd.to_numeric(s, errors='coerce')).sum(axis=1, min_count=1)

    cc = [c for c in df.columns if 'compliance' in c.lower() and df[c].dtype != object]
    if cc:
        df['compliance_score'] = df[cc].sum(axis=1, min_count=1)

    inf_cols = [c for c in ['uses_friends_family_savings','uses_informal_lender'] if c in df.columns]
    if inf_cols:
        df['informality_score'] = df[inf_cols].apply(
            lambda s: pd.to_numeric(s, errors='coerce')).sum(axis=1, min_count=1)
        if 'total_fin_access' in df.columns:
            df['formal_vs_informal'] = df['total_fin_access'].fillna(0) - df['informality_score'].fillna(0)

    stress_cols = [c for c in ['current_problem_cash_flow','problem_sourcing_money'] if c in df.columns]
    if stress_cols:
        df['financial_stress'] = df[stress_cols].apply(
            lambda s: pd.to_numeric(s, errors='coerce')).sum(axis=1, min_count=1)
        df['stress_x_log_income'] = df['financial_stress'].fillna(0) * df['log_income'].fillna(0)

    sat   = pd.to_numeric(df.get('attitude_satisfied_with_achievement',  pd.Series(np.nan, index=df.index)), errors='coerce')
    opt   = pd.to_numeric(df.get('attitude_more_successful_next_year',   pd.Series(np.nan, index=df.index)), errors='coerce')
    stab  = pd.to_numeric(df.get('attitude_stable_business_environment', pd.Series(np.nan, index=df.index)), errors='coerce')
    worry = pd.to_numeric(df.get('attitude_worried_shutdown',            pd.Series(np.nan, index=df.index)), errors='coerce')

    df['optimism_score']  = opt.fillna(0) + stab.fillna(0)
    df['pessimism_score'] = worry.fillna(0)
    df['net_attitude']    = df['optimism_score'] - df['pessimism_score']
    df['achievement_gap'] = opt.fillna(0) - sat.fillna(0)

    for other in ['compliance_score','total_fin_access','resilience_score']:
        if other in df.columns:
            df[f'income_x_{other}'] = df['log_income'] * df[other].fillna(0)

    if 'total_fin_access' in df.columns:
        df['eswatini_x_fin_access'] = df['is_eswatini'] * df['total_fin_access'].fillna(0)
        df['profit_x_access']       = df['profit_margin'] * df['total_fin_access'].fillna(0)
    if 'insurance_score' in df.columns:
        df['eswatini_x_insurance'] = df['is_eswatini'] * df['insurance_score'].fillna(0)
        df['turnover_x_insurance'] = df['log_turnover'].fillna(0) * df['insurance_score'].fillna(0)
    df['eswatini_x_log_income'] = df['is_eswatini'] * df['log_income'].fillna(0)

    if 'informality_score' in df.columns:
        df['eswatini_x_informality'] = df['is_eswatini'] * df['informality_score'].fillna(0)
        df['malawi_x_informality']   = df['is_malawi']   * df['informality_score'].fillna(0)

    h = [c for c in ['profit_margin','compliance_score','total_fin_access',
                      'resilience_score','net_attitude'] if c in df.columns]
    if h:
        df['health_composite'] = df[h].mean(axis=1)

    # ── NEW: Lift-weighted FHI reconstruction ─────────────────────────────────
    # Weights = empirical High rate when feature=1 (from lift analysis)
    lift_weights = {
        'has_loan_account':       0.415,
        'medical_insurance':      0.235,
        'funeral_insurance':      0.199,
        'compliance_income_tax':  0.168,
        'has_debit_card':         0.164,
        'keeps_financial_records':0.118,
        'has_internet_banking':   0.164,
        'motor_vehicle_insurance':0.221,
        'has_insurance':          0.223,
        'has_mobile_money':       0.080,
    }

    parts, weights = [], []
    for col, w in lift_weights.items():
        if col in df.columns:
            e = pd.to_numeric(df[col], errors='coerce')
            parts.append(e * w)
            weights.append(w * e.notna().astype(float))

    if parts:
        total_w = sum(weights).replace(0, np.nan)
        df['fhi_lift_score'] = sum(parts) / total_w

    # Dimension-specific lift scores
    # D1: Savings/Assets — insurance products
    ins_parts = [(pd.to_numeric(df[c], errors='coerce') * w)
                 for c, w in lift_weights.items()
                 if c in df.columns and 'insurance' in c]
    if ins_parts:
        df['fhi_ins_lift'] = sum(ins_parts) / max(sum(lift_weights[c] for c in lift_weights if 'insurance' in c), 1e-6)

    # D2: Credit/Debt — banking products
    bank_cols = ['has_loan_account','has_debit_card','has_internet_banking','compliance_income_tax']
    bank_parts = [(pd.to_numeric(df[c], errors='coerce') * lift_weights.get(c, 0.1))
                  for c in bank_cols if c in df.columns]
    if bank_parts:
        df['fhi_bank_lift'] = sum(bank_parts) / max(sum(lift_weights.get(c, 0.1) for c in bank_cols if c in df.columns), 1e-6)

    # Interaction: loan x insurance (both = very likely High)
    loan = pd.to_numeric(df.get('has_loan_account', pd.Series(np.nan, index=df.index)), errors='coerce')
    funeral = pd.to_numeric(df.get('funeral_insurance', pd.Series(np.nan, index=df.index)), errors='coerce')
    medical = pd.to_numeric(df.get('medical_insurance', pd.Series(np.nan, index=df.index)), errors='coerce')
    debit   = pd.to_numeric(df.get('has_debit_card', pd.Series(np.nan, index=df.index)), errors='coerce')
    records = pd.to_numeric(df.get('keeps_financial_records', pd.Series(np.nan, index=df.index)), errors='coerce')
    comply  = pd.to_numeric(df.get('compliance_income_tax', pd.Series(np.nan, index=df.index)), errors='coerce')

    df['loan_x_funeral']    = loan.fillna(0) * funeral.fillna(0)
    df['loan_x_medical']    = loan.fillna(0) * medical.fillna(0)
    df['loan_x_debit']      = loan.fillna(0) * debit.fillna(0)
    df['funeral_x_debit']   = funeral.fillna(0) * debit.fillna(0)
    df['funeral_x_comply']  = funeral.fillna(0) * comply.fillna(0)
    df['records_x_comply']  = records.fillna(0) * comply.fillna(0)
    df['records_x_funeral'] = records.fillna(0) * funeral.fillna(0)

    # All-formal flag: has loan AND keeps records AND complies
    df['fully_formal'] = ((loan == 1.0) & (records >= 0.5) & (comply == 1.0)).astype(float)
    df['has_any_insurance'] = ((funeral > 0) | (medical > 0)).astype(float)

    return df


train_fe = make_features(train_df)
test_fe  = make_features(test_df)

# Country stats
agg = [c for c in ['log_income','log_expenses','log_turnover','compliance_score',
                    'total_fin_access','profit_margin','resilience_score',
                    'informality_score','financial_stress','fhi_lift_score'] if c in train_fe.columns]
cs = train_fe.groupby('country')[agg].agg(['median','std']).round(6)
cs.columns = [f'ctry_{c}_{s}' for c, s in cs.columns]
cs = cs.reset_index()
train_fe = train_fe.merge(cs, on='country', how='left')
test_fe  = test_fe.merge(cs, on='country', how='left')

for bc in ['log_income','log_expenses','profit_margin','log_turnover']:
    mc, sc2 = f'ctry_{bc}_median', f'ctry_{bc}_std'
    if bc in train_fe.columns and mc in train_fe.columns:
        for df in [train_fe, test_fe]:
            df[f'{bc}_country_zscore'] = ((df[bc] - df[mc]) / df[sc2].replace(0, np.nan)).clip(-5, 5)

rank_cols = [c for c in ['log_income','log_turnover','total_fin_access',
                           'insurance_score','resilience_score','fhi_lift_score'] if c in train_fe.columns]
country_quantiles = {}
for col in rank_cols:
    country_quantiles[col] = {}
    for country in train_fe['country'].unique():
        vals = train_fe.loc[train_fe['country'] == country, col].dropna()
        country_quantiles[col][country] = vals

for df in [train_fe, test_fe]:
    for col in rank_cols:
        df[f'{col}_ctry_rank'] = np.nan
        for country in df['country'].unique():
            mask     = df['country'] == country
            ref_vals = country_quantiles[col].get(country, pd.Series(dtype=float))
            if len(ref_vals) == 0:
                continue
            df.loc[mask, f'{col}_ctry_rank'] = df.loc[mask, col].apply(
                lambda x: (ref_vals < x).mean() if pd.notna(x) else np.nan
            )

print(f"Features: {train_fe.shape[1]}")

drop   = [c for c in ['Target','ID','FHI'] if c in train_fe.columns]
X      = train_fe.drop(columns=drop)
y      = train_fe['Target']
X_test = test_fe.drop(columns=[c for c in ['ID','FHI'] if c in test_fe.columns])
shared = [c for c in X.columns if c in X_test.columns]
X, X_test = X[shared].reset_index(drop=True), X_test[shared].reset_index(drop=True)

le    = LabelEncoder()
y_enc = le.fit_transform(y)
n_cls = len(le.classes_)
print(f"Classes: {le.classes_}  |  X shape: {X.shape}")

cat_cols = X.select_dtypes(include=['object','category']).columns.tolist()
cat_idx  = [X.columns.get_loc(c) for c in cat_cols]
for df in [X, X_test]:
    for c in cat_cols:
        df[c] = df[c].astype(str).fillna('Missing').replace({'nan':'Missing'})


# ---- Two-stage model with pseudo-labelling ----
# Stage 1: Low vs not Low (CatBoost). Stage 2: Medium vs High (XGBoost).
SEEDS = [42, 7, 2024]
THRESHOLDS = [0.4, 0.5, 0.6]   # stage 1: minimum P(not Low)
PSEUDO_MIN = 0.90

low, med, high = (list(le.classes_).index(c) for c in ['Low', 'Medium', 'High'])
X_num, X_test_num = X.copy(), X_test.copy()
for c in cat_cols:
    codes = {v: i for i, v in enumerate(sorted(set(X[c]) | set(X_test[c])))}
    X_num[c], X_test_num[c] = X[c].map(codes), X_test[c].map(codes)


def fit_two_stage(tr, extra_idx, extra_y, seed):
    """Train both stages on rows `tr` plus pseudo-labelled test rows."""
    X1 = pd.concat([X.iloc[tr], X_test.iloc[extra_idx]], ignore_index=True)
    X2 = pd.concat([X_num.iloc[tr], X_test_num.iloc[extra_idx]], ignore_index=True)
    yy = np.concatenate([y_enc[tr], extra_y]).astype(int)

    s1 = CatBoostClassifier(iterations=1200, learning_rate=0.03, depth=7,
                            random_seed=seed, cat_features=cat_idx,
                            verbose=0, allow_writing_files=False)
    s1.fit(X1, (yy != low).astype(int))

    keep = yy != low
    s2 = XGBClassifier(n_estimators=600, learning_rate=0.03, max_depth=5,
                       subsample=0.8, colsample_bytree=0.8, random_state=seed)
    s2.fit(X2[keep], (yy[keep] == high).astype(int))
    return s1, s2


def predict_proba(models, frame, frame_num):
    s1, s2 = models
    return s1.predict_proba(frame)[:, 1], s2.predict_proba(frame_num)[:, 1]


def decide(p_not_low, p_high, t):
    return np.where(p_not_low < t, low, np.where(p_high >= 0.5, high, med))


def joint(p_not_low, p_high):
    out = np.zeros((len(p_not_low), n_cls))
    out[:, low] = 1 - p_not_low
    out[:, med] = p_not_low * (1 - p_high)
    out[:, high] = p_not_low * p_high
    return out


oof_p1, oof_p2 = np.zeros(len(X)), np.zeros(len(X))
test_p1, test_p2 = np.zeros(len(X_test)), np.zeros(len(X_test))
none = np.array([], dtype=int)

for seed in SEEDS:
    # Cross-validation models, without pseudo-labels
    cv1, cv2 = np.zeros(len(X_test)), np.zeros(len(X_test))
    for tr, vl in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y_enc):
        models = fit_two_stage(tr, none, none, seed)
        p1, p2 = predict_proba(models, X.iloc[vl], X_num.iloc[vl])
        oof_p1[vl] += p1 / len(SEEDS)
        oof_p2[vl] += p2 / len(SEEDS)
        p1, p2 = predict_proba(models, X_test, X_test_num)
        cv1 += p1 / 5
        cv2 += p2 / 5

    # As in v19: pseudo-label confident test rows, refit on everything, blend 40/60
    probs = joint(cv1, cv2)
    idx = np.where(probs.max(axis=1) >= PSEUDO_MIN)[0]
    full = fit_two_stage(np.arange(len(X)), idx, probs[idx].argmax(axis=1), seed)
    p1, p2 = predict_proba(full, X_test, X_test_num)
    test_p1 += (0.4 * cv1 + 0.6 * p1) / len(SEEDS)
    test_p2 += (0.4 * cv2 + 0.6 * p2) / len(SEEDS)
    print(f"Seed {seed} done | {len(idx)} pseudo-labelled rows")

for t in THRESHOLDS:
    acc = accuracy_score(y_enc, decide(oof_p1, oof_p2, t))
    preds = le.inverse_transform(decide(test_p1, test_p2, t))
    name = f"submission_two_stage_t{int(t * 100)}.csv"
    pd.DataFrame({"ID": test_df["ID"], "Target": preds}).to_csv(name, index=False)
    print(f"{name} | out-of-fold accuracy before pseudo-labels {acc:.4f}")
