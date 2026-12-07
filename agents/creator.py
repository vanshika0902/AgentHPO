import json, os, re
from llm import llm
from space import build_background, SPACE
from space import clip_to_space

SYSTEM = ("You are an expert machine learning engineer tuning XGBoost "
          "hyperparameters. Reply with JSON only.")


def format_history(L, mode):
    """What the Creator sees from past trials (methods C/D/E). Never uses test_score."""
    if not L:
        return "No trials yet. Propose a sensible starting configuration."
    blocks = []
    for i, rec in enumerate(L, 1):
        lines = [f"### Trial {i}", f"Hyperparameters: {json.dumps(rec['hps'])}"]
        if mode == "full":
            lines.append(f"Your rationale then: {rec['rationale']}")
        if mode in ("curves", "full"):
            lines.append("Training curves:\n" + rec["curves"])
        if mode == "full":
            lines.append("Analysis: " + rec["analysis"])
        lines.append(f"Validation R^2: {rec['val_score']}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def parse_json(text):
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                pass
    return None


# ---------------- original JSON Creator (default) ----------------
def create_json(L, mode="full", seed=0, n_trials=10):
    t = len(L) + 1
    best = max((r["val_score"] for r in L), default=None)
    best_line = f"Best validation R^2 so far: {best}." if best is not None else ""

    prompt = f"""{build_background()}
## History of previous trials
{format_history(L, mode)}

## Your task
This is trial {t} of {n_trials}. {best_line}
Propose the next hyperparameters to maximize validation R^2. Stay inside the
ranges and try something different from earlier trials.
Reply with JSON only, in exactly this format (all 9 hyperparameters, numeric values):
{{"rationale": "Train/val gap is large, so I reduce depth and add regularization.",
  "hyperparameters": {{"max_depth": 5, "learning_rate": 0.05, "min_child_weight": 3,
    "subsample": 0.8, "colsample_bytree": 0.8, "n_estimators": 400,
    "gamma": 0.1, "reg_alpha": 0.5, "reg_lambda": 0.8}}}}
Use your own values, not these."""
    
    text = llm(prompt, system=SYSTEM, json_mode=True, temperature=1.0,
               seed=seed * 1000 + t)
    obj = parse_json(text)
    
    if not isinstance(obj, dict):
        return None, "PARSE FAILURE: " + text[:200]
    return obj.get("hyperparameters", obj), str(obj.get("rationale", ""))


# ---------------- paper Creator (Appendix A.5, ReAct) ----------------
A5_TEMPLATE = """You are a task creation AI expert in machine learning that required to optimize the model's hyperparameter settings to accomplish the final objective. To achieve this, you need to check the previous hyperparameter tuning plan and completed tasks results. Based on this information, generate a new sub-task for the task execution agent that can solve the sub-task.
Below is the basic information about the experimental settings:
{background}
To accomplish the task, you have access to the following tools:

Name: "LoadHistoricalTrainingLogs"
Description: "This tool is designed for easily loading and reviewing model training logs. It automatically accesses records of loss and accuracy metrics from different hyper-parameter settings."

Format your response as follows:

Objective: Define the final goal
Thought: Describe your reasoning process
Action: Specify the action to take; valid actions are 'Final Answer' or LoadHistoricalTrainingLogs
Action Input: Input for the action
Observation: Outcome of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: Define your thought
Final Answer: The proposed hyper-parameters for the task. Reply with JSON only, in exactly this format (all 9 hyperparameters, numeric values):
{{"rationale": "Train/val gap is large, so I reduce depth and add regularization.",
  "hyperparameters": {{"max_depth": 5, "learning_rate": 0.05, "min_child_weight": 3,
    "subsample": 0.8, "colsample_bytree": 0.8, "n_estimators": 400,
    "gamma": 0.1, "reg_alpha": 0.5, "reg_lambda": 0.8}}}}
Use your own values, not these.

Analyze the completed tasks and their outcomes. Propose a new task focused on unexplored hyperparameter spaces or optimization techniques to methodically reach the final objective. 
The task executor will adjust hyperparameters and run the training script. 
Ensure your proposed hyperparameters are distinct from those previously tested, and state your recommendation as the 'Final Answer'.
Objective: {optim_goal}
Thought:"""


def parse_final_answer(text):
    """Final Answer may be JSON or lines like 'max_depth: 6'. Returns dict or None."""
    obj = parse_json(text)
    if isinstance(obj, dict):
        return obj.get("hyperparameters", obj)
    found = {}
    for name in SPACE:
        m = re.search(rf"{name}[\"'`*\s]*[:=]\s*[\"']?(-?\d+\.?\d*(?:[eE][-+]?\d+)?)", text)
        if m:
            found[name] = float(m.group(1))
    return found or None

def _extract_answer(text):
    """Accept 'Final Answer: ...', 'Action: Final Answer' + 'Action Input: ...',
    or any Action Input that lists at least 5 hyperparameters."""
    cands = []
    if "Final Answer:" in text:
        cands.append(text.split("Final Answer:", 1)[1])
    m = re.search(r"Action:\s*\**Final Answer\**\s*\nAction Input:\s*(.*)", text, re.S)
    if m:
        cands.append(m.group(1))
    cands += re.findall(r"Action Input:\s*(.*)", text)
    for c in cands:
        hps = parse_final_answer(c)
        if hps and len(hps) >= 5:          # ignore prose that mentions only one or two HPs
            return hps
    return None

def _short_history(L, mode):
    """History for the tool, with curves thinned to ~6 points to avoid echoing."""
    txt = format_history(L, mode)
    out = []
    for line in txt.split("\n"):
        if line.startswith("round "):
            r = int(line.split(":")[0].split()[1])
            if r % 100 != 0 and not line.startswith("round 299"):
                continue
        out.append(line)
    return "\n".join(out)


def _cut(text):
    """Drop anything the model invented after its own 'Observation:'."""
    return text.split("Observation:")[0]


def create_paper(L, mode="full", seed=0, n_trials=10, max_steps=3, retries=1):
    t = len(L) + 1
    objective = ("Tuning the hyperparameters of an XGBoost regression model "
                 "to maximize the validation R^2.")
    head = A5_TEMPLATE.format(background=build_background(), optim_goal=objective)
    prior = {json.dumps(r["hps"], sort_keys=True) for r in L}

    for attempt in range(retries + 1):
        scratch, thought = "", ""
        # 1) ReAct steps: let the model ask for the tool (skipped on trial 1)
        for step in range(max_steps if L else 0):
            s = seed * 1000 + t * 10 + step + attempt * 100000
            text = _cut(llm(head + scratch, system="", json_mode=False,
                            temperature=1.0, seed=s, stop=["Observation:"]))
            if not thought:
                thought = text.split("Action")[0].strip()[:500]
            hps = _extract_answer(text)
            if hps:
                break_out = hps
                clean, _ = clip_to_space(break_out)
                if json.dumps(clean, sort_keys=True) not in prior or attempt == retries:
                    return break_out, thought

                
            if "LoadHistoricalTrainingLogs" in text:
                scratch += (text.rstrip() + f"\nObservation: {_short_history(L, mode)}\n"
                            "Thought: I now know the final answer\nFinal Answer:")
                break
            scratch += text.rstrip() + "\nThought:"

        # 2) forced answer: pre-fill so the model only completes the JSON
        if not scratch:
            scratch = ("Action: LoadHistoricalTrainingLogs\nAction Input: all\n"
                       "Observation: No trials yet. Propose a sensible starting configuration.\n"
                       "Thought: I now know the final answer\nFinal Answer:")
        s = seed * 1000 + t * 10 + 9 + attempt * 100000
        text = llm(head + scratch + ' {"max_depth":', system="", json_mode=False,
                   temperature=1.0, seed=s, stop=["Observation:", "\nThought:"])
        hps = parse_final_answer('{"max_depth":' + _cut(text))
        if hps and len(hps) >= 5:
            clean, _ = clip_to_space(hps)
            if json.dumps(clean, sort_keys=True) not in prior or attempt == retries:
                return hps, (thought or "A.5 ReAct (forced final answer)")
    return None, "PARSE FAILURE after retries"


def create(L, mode="full", seed=0, n_trials=10):
    if os.environ.get("CREATOR", "json") == "paper":
        print("Paper create prompt used")
        return create_paper(L, mode, seed, n_trials)
    return create_json(L, mode, seed, n_trials)
