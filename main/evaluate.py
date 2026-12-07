import json, glob
import numpy as np
import matplotlib.pyplot as plt
from task import RESULTS

MILESTONES = [1, 3, 5, 10]
LLM_DIR = f"{RESULTS}/ollama_llama3.1-8b"
BASE_DIR = f"{RESULTS}/baselines"



LLM = f"{RESULTS}/ollama_llama3.1-8b"      # base folder; "_llmexec" is added below

METHODS = {
    "C: scores": (LLM + "_llmexec", "agent_scores"),
    "D: curves": (LLM + "_llmexec", "agent_curves"),
    "E: full":   (LLM + "_llmexec", "agent_full"),
}


def load(folder, prefix):
    out = {}
    for f in glob.glob(f"{folder}/{prefix}_seed*.json"):
        d = json.load(open(f))
        out[d["seed"]] = d["trials"]
    return out


def curve(trials, key):
    """Best-so-far chosen by VALIDATION score; returns `key` of that best trial."""
    best_val, best_key, out = -1e9, None, []
    for t in trials:
        if t["val_score"] > best_val:
            best_val, best_key = t["val_score"], t.get(key)
        out.append(best_key)
    return out


data = {m: load(*v) for m, v in METHODS.items()}
data = {m: d for m, d in data.items() if d}          # drop methods with no files
common = set.intersection(*[set(d) for d in data.values()])
print("common seeds:", sorted(common))

rows, plt_data = [], {}
for m, runs in data.items():
    seeds = sorted(s for s in runs if s in common)
    val = np.array([curve(runs[s], "val_score") for s in seeds])
    plt_data[m] = val
    row = [m]
    for k in MILESTONES:
        row.append(f"{val[:, k-1].mean():.4f} ± {val[:, k-1].std():.4f}")
    t = [curve(runs[s], "test_score") for s in seeds]
    if t[0][0] is None:                               # validation-only task
        row.append("n/a")
    else:
        t = np.array(t, dtype=float)
        row.append(f"{t[:, -1].mean():.4f} ± {t[:, -1].std():.4f}")
    rows.append(row)

hdr = ["Method"] + [f"val@{k}" for k in MILESTONES] + ["test@10"]
w = [max(len(str(r[i])) for r in rows + [hdr]) for i in range(len(hdr))]
for r in [hdr] + rows:
    print(" | ".join(str(c).ljust(w[i]) for i, c in enumerate(r)))

plt.figure(figsize=(7, 4.5))
for m, v in plt_data.items():
    mu, sd = v.mean(0), v.std(0)
    x = np.arange(1, v.shape[1] + 1)
    plt.plot(x, mu, marker="o", label=m)
    plt.fill_between(x, mu - sd, mu + sd, alpha=0.12)
plt.xlabel("Trial")
plt.ylabel("Best-so-far validation R²")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{RESULTS}/trajectory.png", dpi=200)
print(f"saved {RESULTS}/trajectory.png")
