import os, json, hashlib, pathlib, random, urllib.request, urllib.error

PROVIDER = os.environ.get("LLM_PROVIDER", "ollama")
MODEL = os.environ.get("LLM_MODEL", "llama3.1:8b")
OLLAMA_URL = "http://localhost:11434/api/chat"
CACHE_DIR = pathlib.Path("llm_cache")
CACHE_DIR.mkdir(exist_ok=True)


def _mock(prompt, json_mode, seed):
    if json_mode:
        from space import sample_random
        rng = random.Random(seed)
        return json.dumps({"rationale": "MOCK: random proposal for pipeline testing.",
                           "hyperparameters": sample_random(rng)})
    return "MOCK SUMMARY: pipeline test, no real analysis."


def _ollama(prompt, system, json_mode, temperature, seed, stop=None):
    body = {
        "model": MODEL,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": prompt}],
        "stream": False,
        "options": {"temperature": temperature, "seed": seed, "num_ctx": 8192},
    }
    if stop:
        body["options"]["stop"] = stop
    if json_mode:
        body["format"] = "json"
    req = urllib.request.Request(OLLAMA_URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.load(r)["message"]["content"]
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"Ollama HTTP {e.code} | model={MODEL!r} | {e.read().decode()[:300]}") from None


def llm(prompt, system="", json_mode=False, temperature=1.0, seed=0, stop=None):
    """The ONLY function that talks to a model. Cached on disk."""
    key = [PROVIDER, MODEL, system, prompt, json_mode, temperature, seed]
    if stop:
        key.append(stop)            # old cache entries (no stop) keep working
    path = CACHE_DIR / (hashlib.sha256(json.dumps(key).encode()).hexdigest() + ".json")
    if path.exists():
        return json.load(open(path))["text"]

    if PROVIDER == "mock":
        text = _mock(prompt, json_mode, seed)
    elif PROVIDER == "ollama":
        text = _ollama(prompt, system, json_mode, temperature, seed, stop)
    else:
        raise ValueError(f"unknown provider {PROVIDER!r}")
        json.dump({"provider": PROVIDER, "model": MODEL, "text": text}, open(path, "w"))
        
    if os.environ.get("LLM_TRACE") == "1":
        with open("llm_trace.log", "a", encoding="utf-8") as f:
            f.write(f"\n{'#'*70}\nPROMPT:\n{prompt}\n\nREPLY:\n{text}\n")
    return text
