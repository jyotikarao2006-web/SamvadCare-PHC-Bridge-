"""python ml/evaluate.py [--model adapter_dir|model.gguf] [--file data/test.jsonl] [--n 1000]"""
import argparse, json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from phc_core.lexicon import rule_predict
from phc_core.metrics import score, table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="data/test.jsonl")
    ap.add_argument("--model")
    ap.add_argument("--n", type=int, default=0, help="random sample size (0 = all)")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.file, encoding="utf-8")]
    if a.n:
        random.Random(0).shuffle(rows); rows = rows[:a.n]
    if a.model:
        from phc_core.predict import load_llm
        predict = load_llm(a.model)
    else:
        predict = rule_predict
    print(table(score(rows, [predict(r["text"], r["lang"]) for r in rows])))


if __name__ == "__main__":
    main()
