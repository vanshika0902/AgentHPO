import os

TASK = os.environ.get("TASK", "california")
RESULTS = "results" if TASK == "california" else f"results/{TASK}"
USE_TEST = TASK in ("california", "california_fe")
