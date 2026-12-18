"""Backend inference for the fine-tuned extractor.

load_llm(path) accepts:
  * "ollama:<name>"  (Ollama running locally - easiest on Windows)
  * a .gguf file  (CPU, needs llama-cpp-python)
  * a LoRA adapter folder (needs peft + transformers; GPU recommended)
  * a merged HF model folder
Output is validated; on any failure it falls back to the rule baseline.
"""
import os
from pathlib import Path

from .lexicon import SYMPTOM_LIST, build_prompt, parse_json_safe, rule_predict


def clean(d, text, lang):
    if not d or not isinstance(d.get("complaints"), list):
        return rule_predict(text, lang)
    comps = []
    for c in d["complaints"]:
        if isinstance(c, dict) and c.get("symptom") in SYMPTOM_LIST:
            dd = c.get("duration_days")
            comps.append({"symptom": c["symptom"], "duration_days": dd if isinstance(dd, int) else None})
    age = d.get("age_years")
    return {"age_years": age if isinstance(age, int) else None, "complaints": comps}


def _gguf(path):
    from llama_cpp import Llama
    llm = Llama(model_path=path, n_ctx=1024, n_threads=os.cpu_count() or 4, verbose=False)

    def predict(text, lang):
        out = llm.create_chat_completion(
            messages=[{"role": "user", "content": build_prompt(lang, text)}],
            max_tokens=200, temperature=0.0)
        return clean(parse_json_safe(out["choices"][0]["message"]["content"]), text, lang)
    return predict


def _hf(path):
    from transformers import AutoTokenizer
    if (Path(path) / "adapter_config.json").exists():
        from peft import AutoPeftModelForCausalLM
        model = AutoPeftModelForCausalLM.from_pretrained(path, torch_dtype="auto", device_map="auto")
    else:
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype="auto", device_map="auto")
    tok = AutoTokenizer.from_pretrained(path)

    def predict(text, lang):
        msgs = [{"role": "user", "content": build_prompt(lang, text)}]
        inp = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                      return_dict=True).to(model.device)
        out = model.generate(**inp, max_new_tokens=200, do_sample=False)
        s = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
        return clean(parse_json_safe(s), text, lang)
    return predict


def _ollama(model):
    """Run the GGUF through Ollama (easy on Windows): LLM_MODEL=ollama:phc-gemma"""
    import requests
    url = os.environ.get("OLLAMA_URL", "http://localhost:11434")
    timeout = int(os.environ.get("LLM_TIMEOUT", "90"))

    def predict(text, lang):
        try:
            r = requests.post(f"{url}/api/chat", timeout=timeout, json={
                "model": model, "stream": False, "keep_alive": "30m",
                "messages": [{"role": "user", "content": build_prompt(lang, text)}],
                "options": {"temperature": 0, "num_predict": 160}})
            r.raise_for_status()
            return clean(parse_json_safe(r.json()["message"]["content"]), text, lang)
        except Exception:  # noqa: BLE001 - never break the visit; fall back to rules
            return rule_predict(text, lang)
    return predict


def load_llm(path):
    path = str(path)
    if path.startswith("ollama:"):
        return _ollama(path.split(":", 1)[1])
    return _gguf(path) if path.endswith(".gguf") else _hf(path)
