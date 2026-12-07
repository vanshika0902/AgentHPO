import json, os, sys, time
from llm import PROVIDER, MODEL
from creator import create
from space import clip_to_space
from executor import execute, execute_llm
from task import TASK, RESULTS

EXEC = os.environ.get("EXECUTOR", "rules")      # "rules" (old) or "llm" (new)
CRE = os.environ.get("CREATOR", "json")
OUT = (f"{RESULTS}/{PROVIDER}_{MODEL.replace(':', '-')}"
       + ("_llmexec" if EXEC == "llm" else "")
       + ("_paperA5" if CRE == "paper" else ""))

def log_trial(path, mode, seed, t, hps, why, rec, notes):
    block = (f"\n{'='*70}\n[{mode} seed {seed}] TRIAL {t}\n"
             f"CREATOR RATIONALE:\n{why}\n\n"
             f"HYPERPARAMETERS: {json.dumps(hps)}\n"
             f"CLIP NOTES: {notes}\n\n"
             f"TRAINING CURVES:\n{rec.get('curves')}\n\n"
             f"EXECUTOR ANALYSIS:\n{rec['analysis']}\n\n"
             f"VAL R2: {rec['val_score']}  fallback={rec.get('executor_fallback', False)}\n")
    if rec.get("transcript"):
        block += f"\nEXECUTOR REACT TRANSCRIPT:\n{rec['transcript']}\n"
    open(path, "a", encoding="utf-8").write(block)
    print(block.split("TRAINING CURVES")[0])        # live: rationale + HPs
    print("EXECUTOR ANALYSIS:", rec["analysis"][:300], "\n")


def run_agent(mode, seed, n_trials=10):
    os.makedirs(OUT, exist_ok=True)
    path = f"{OUT}/agent_{mode}_seed{seed}.json"
    if os.path.exists(path):
        print("skip (exists):", path)
        return json.load(open(path))

    L, trials = [], []
    for t in range(1, n_trials + 1):
        t0 = time.time()
        raw, why = create(L, mode=mode, seed=seed, n_trials=n_trials)  # Creator
        hps, notes = clip_to_space(raw)                                # validate
        rec = (execute_llm if EXEC == "llm" else execute)(hps, seed=seed)                               # Executor
        rec["rationale"] = why
        L.append(rec) 
        log_trial(f"{OUT}/thinking_{mode}_seed{seed}.log", mode, seed, t, hps, why, rec, notes)                                                 # log L
        trials.append({
            "trial": t, "hps": hps, "rationale": why,
            "clip_notes": notes, "parse_failed": raw is None,
            "val_score": rec["val_score"], "test_score": rec.get("test_score"),
            "analysis": rec["analysis"],
            "executor_fallback": rec.get("executor_fallback", False),
            "curves": rec.get("curves"),
        })
        best = max(x["val_score"] for x in trials)
        print(f"[{mode} s{seed}] trial {t}/{n_trials} val={rec['val_score']} "
              f"best={best} fixes={len(notes)} ({time.time()-t0:.0f}s)")

    result = {"mode": mode, "seed": seed, "provider": PROVIDER, "model": MODEL,
              "trials": trials}
    json.dump(result, open(path, "w"), indent=2)
    return result


if __name__ == "__main__":
    mode = sys.argv[1]                       # scores | curves | full
    seeds = [int(s) for s in sys.argv[2].split(",")]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    for s in seeds:
        run_agent(mode, s, n)
