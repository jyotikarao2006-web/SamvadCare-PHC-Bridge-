"""Generate a synthetic multilingual symptom dataset (6 languages) with gold labels.

python ml/make_dataset.py --per-lang 2500
Writes data/{train,val,test}.jsonl  rows: {id, lang, text, target}
Splits are by unique text (no leakage). Also writes data/asr_prompts.csv:
sentences for your team to READ ALOUD (or TTS) to build in-domain ASR audio.
"""
import argparse, csv, hashlib, json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from phc_core.lexicon import LANGS, SYMPTOMS, AGE, STOP, sentence

DIGIT0 = {'hi': 0x966, 'mr': 0x966, 'bn': 0x9E6, 'ta': 0xBE6, 'te': 0xC66, 'kn': 0xCE6}



def make_example(lang, rng, noise=0.08):
    syms = rng.sample(sorted(SYMPTOMS[lang]), rng.choice([1, 1, 2, 2, 3]))
    parts, comps = [], []
    age = rng.choice([None, rng.randint(1, 85)])
    if age:
        parts.append(AGE[lang].format(n=age) + STOP[lang])
    for s in syms:
        d = rng.choice([None] + list(range(1, 15)))
        parts.append(sentence(lang, s, d))
        comps.append({"symptom": s, "duration_days": d})
    rng.shuffle(parts)
    comps.sort(key=lambda c: c["symptom"])
    # ASR-style variation: punctuation often missing / replaced by commas
    bare = [p.rstrip(STOP[lang]) for p in parts]
    joiner = rng.choice([STOP[lang] + " ", STOP[lang] + " ", ", ", " "])
    text = joiner.join(bare) + (STOP[lang] if joiner.startswith(STOP[lang]) else "")
    if rng.random() < 0.25:  # native-script digits, as Whisper often outputs
        text = "".join(chr(DIGIT0[lang] + int(c)) if c.isdigit() else c for c in text)
    if rng.random() < noise:  # drop one character (recognition error)
        idx = [i for i, c in enumerate(text) if not c.isdigit() and c != " "]
        i = rng.choice(idx)
        text = text[:i] + text[i + 1:]
    return {"lang": lang, "text": text,
            "target": {"age_years": age, "complaints": comps}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-lang", type=int, default=25039)  # x6 = 150,234 rows
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    rng, seen, splits = random.Random(a.seed), set(), {"train": [], "val": [], "test": []}
    for lang in LANGS:
        n, tries = 0, 0
        while n < a.per_lang and tries < a.per_lang * 20:
            tries += 1
            ex = make_example(lang, rng)
            if ex["text"] in seen:
                continue
            seen.add(ex["text"]); n += 1
            h = int(hashlib.md5(ex["text"].encode()).hexdigest(), 16) % 100
            sp = "test" if h < 10 else "val" if h < 20 else "train"
            ex["id"] = f"{lang}-{n:05d}"
            splits[sp].append(ex)
    out = Path(a.out); out.mkdir(exist_ok=True)
    for sp, rows in splits.items():
        with open(out / f"{sp}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(sp, len(rows))
    with open(out / "asr_prompts.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "lang", "text"])
        for r in splits["train"][:400] + splits["test"][:100]:
            w.writerow([r["id"], r["lang"], r["text"]])


if __name__ == "__main__":
    main()
