import json, numpy as np, pandas as pd, xgboost as xgb
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from llm import llm

d = fetch_california_housing(as_frame=True)
X, y = d.data, d.target
# SAME outer split as train.py (60/20/20, random_state=0)
Xtmp, Xte, ytmp, yte = train_test_split(X, y, test_size=0.2, random_state=0)
Xtr, Xva, ytr, yva = train_test_split(Xtmp, ytmp, test_size=0.25, random_state=0)
# feature SEARCH uses an inner split of the training part only
Xfit, Xhold, yfit, yhold = train_test_split(Xtr, ytr, test_size=0.25, random_state=1)

SAFE = {"len": len, "min": min, "max": max, "abs": abs, "round": round}

def apply(codes, A):
    for c in codes:
        ns = {"__builtins__": SAFE, "pd": pd, "np": np, "df": A.copy()}
        exec(c, ns)
        A = ns["df"]
    return A.replace([np.inf, -np.inf], np.nan)

def fit_score(codes, tr, ytr_, ev, yev, seed=0, n=300, lr=0.1, depth=6):
    a, b = apply(codes, tr), apply(codes, ev)
    m = xgb.XGBRegressor(n_estimators=n, learning_rate=lr, max_depth=depth,
                         tree_method="hist", random_state=seed).fit(a, ytr_)
    return r2_score(yev, m.predict(b))

EXAMPLES = '''Examples of useful row-wise features (illustration, do not copy blindly):
1. {"explanation": "Bedroom share of rooms", "code": "df['bed_ratio'] = df['AveBedrms'] / df['AveRooms']"}
2. {"explanation": "Rooms per occupant: crowding", "code": "df['rooms_per_person'] = df['AveRooms'] / df['AveOccup']"}
3. {"explanation": "Distance to San Francisco (fixed constants, row-wise)", "code": "df['d_sf'] = np.sqrt((df['Latitude']-37.77)**2 + (df['Longitude']+122.42)**2)"}
4. {"explanation": "Distance to Los Angeles", "code": "df['d_la'] = np.sqrt((df['Latitude']-34.05)**2 + (df['Longitude']+118.24)**2)"}
5. {"explanation": "Income times rooms", "code": "df['inc_x_rooms'] = df['MedInc'] * df['AveRooms']"}
6. {"explanation": "Log of crowded population", "code": "df['log_pop'] = np.log1p(df['Population'])"}
'''

accepted, history = [], []
best = fit_score([], Xfit, yfit, Xhold, yhold)
print("baseline inner-holdout R2:", round(best, 4))

for it in range(8):
    prompt = f"""You are a data scientist doing feature engineering for California house value prediction.
Columns of DataFrame `df`: {list(Xfit.columns)} (all numeric; MedInc in 10k USD, AveRooms/AveBedrms/AveOccup are per household,
Latitude/Longitude locate the block).

{EXAMPLES}
Features ALREADY ACCEPTED (do not repeat): {accepted if accepted else "none yet"}
Recent attempts (explanation, holdout R2 change; negative or ~0 = did not help): {history[-4:]}

Write Python that adds 1 to 3 NEW numeric columns to `df`.
Rules: row-wise only (no target, no dataset-wide statistics like mean/std/rank), no imports (pd and np exist),
keep existing columns, avoid division by zero, use a different idea from accepted and failed ones.
Reply JSON only: {{"explanation": "...", "code": "df['new_col'] = ..."}}"""
    try:
        obj = json.loads(llm(prompt, system="Reply with JSON only.", json_mode=True,
                             temperature=0.7, seed=it))
        code = obj["code"]
        s = fit_score(accepted + [code], Xfit, yfit, Xhold, yhold)
    except Exception as e:
        history.append(("error", str(e)[:60])); print("it", it, "error:", e); continue
    gain = s - best
    history.append((obj.get("explanation", "")[:60], round(gain, 4)))
    print(f"it {it}: gain {gain:+.4f} | {obj.get('explanation','')[:80]}")
    if gain > 0.001:
        accepted.append(code); best = s

json.dump(accepted, open("features_cal.json", "w"), indent=2)
print("accepted", len(accepted))

# ---------- Stage 2: raw vs engineered on the FIXED val/test split ----------
configs = {"default": dict(n=300, lr=0.1, depth=6),
           "tuned-ish": dict(n=500, lr=0.05, depth=6)}
print("\nconfig     | feats      | val R2 (mean±std, 5 seeds) | test R2")
for cname, c in configs.items():
    for fname, codes in [("raw", []), ("engineered", accepted)]:
        v = [fit_score(codes, Xtr, ytr, Xva, yva, seed=s, **c) for s in range(5)]
        t = [fit_score(codes, Xtr, ytr, Xte, yte, seed=s, **c) for s in range(5)]
        print(f"{cname:10s} | {fname:10s} | {np.mean(v):.4f} ± {np.std(v):.4f}        | {np.mean(t):.4f} ± {np.std(t):.4f}")
