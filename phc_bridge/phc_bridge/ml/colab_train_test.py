# %% [markdown]
# # PHC Bridge - fine-tune Gemma 3 (Unsloth) on 150,234 multilingual clinical rows
# **Runtime > Change runtime type > T4 GPU**, then Run all.
# Upload `phc_colab_bundle.zip` when asked (contains data/ + phc_core/).
# Outputs: LoRA adapter zip + GGUF (CPU) model for your Django backend, and a test report.

# %% 1. Install
import os
os.system("pip install -q unsloth")  # if this breaks, copy the install cell of the official Unsloth Gemma-3 notebook

# %% 2. Get the data bundle
if not os.path.exists("phc_core"):
    from google.colab import files
    up = files.upload()  # pick phc_colab_bundle.zip
    os.system(f"unzip -q -o '{next(iter(up))}'")
print(os.listdir("."), os.listdir("data"))

# %% 3. Config  (edit here)
MODEL    = "unsloth/gemma-3-4b-it"   # use "unsloth/gemma-3-1b-it" for a faster / smaller CPU model
N_TRAIN  = 24000    # rows used from the 120,458 train rows (templated data saturates fast). Raise for more.
EPOCHS   = 1
BATCH, GRAD_ACC, LR, MAXLEN = 8, 2, 2e-4, 768
N_TEST   = 900      # held-out rows sampled for testing (of 14,859)
OUT      = "phc_out"

# %% 4. Load model + LoRA
import json, random, sys, shutil, glob
sys.path.insert(0, ".")
from unsloth import FastModel
from unsloth.chat_templates import get_chat_template, train_on_responses_only
from datasets import Dataset
from trl import SFTTrainer, SFTConfig
from phc_core.lexicon import build_prompt, parse_json_safe, SYMPTOM_LIST
from phc_core.metrics import score, table

model, tokenizer = FastModel.from_pretrained(MODEL, max_seq_length=MAXLEN, load_in_4bit=True)
model = FastModel.get_peft_model(
    model, finetune_vision_layers=False, finetune_language_layers=True,
    finetune_attention_modules=True, finetune_mlp_modules=True,
    r=16, lora_alpha=16, lora_dropout=0, bias="none", random_state=3407)
tokenizer = get_chat_template(tokenizer, chat_template="gemma-3")
tok = getattr(tokenizer, "tokenizer", tokenizer)  # Gemma-3 may return a processor

# %% 5. Data
def read(path, n=None, seed=0):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    random.Random(seed).shuffle(rows)
    return rows[:n] if n else rows

def to_ds(rows):
    texts = []
    for r in rows:
        convo = [{"role": "user", "content": build_prompt(r["lang"], r["text"])},
                 {"role": "assistant", "content": json.dumps(r["target"], ensure_ascii=False)}]
        texts.append(tokenizer.apply_chat_template(convo, tokenize=False).removeprefix("<bos>"))
    return Dataset.from_dict({"text": texts})

train_ds, val_ds = to_ds(read("data/train.jsonl", N_TRAIN)), to_ds(read("data/val.jsonl", 300))
print(len(train_ds), "train rows;", train_ds[0]["text"][:400])

# %% 6. Train
trainer = SFTTrainer(
    model=model, tokenizer=tokenizer, train_dataset=train_ds, eval_dataset=val_ds,
    args=SFTConfig(dataset_text_field="text", per_device_train_batch_size=BATCH,
                   gradient_accumulation_steps=GRAD_ACC, warmup_steps=20, num_train_epochs=EPOCHS,
                   learning_rate=LR, logging_steps=25, eval_strategy="steps", eval_steps=250,
                   optim="adamw_8bit", weight_decay=0.01, lr_scheduler_type="linear",
                   seed=3407, report_to="none", output_dir=f"{OUT}/ckpt", save_strategy="no"))
trainer = train_on_responses_only(trainer, instruction_part="<start_of_turn>user\n",
                                  response_part="<start_of_turn>model\n")
trainer.train()

# %% 7. Save adapter FIRST (so nothing is lost if a later step fails)
os.makedirs(OUT, exist_ok=True)
model.save_pretrained(f"{OUT}/lora"); tokenizer.save_pretrained(f"{OUT}/lora")
shutil.make_archive("phc_lora", "zip", f"{OUT}/lora")
print("saved phc_lora.zip")

# %% 8. TEST on held-out rows (never seen in training)
FastModel.for_inference(model)
tok.padding_side = "left"
test_rows = read("data/test.jsonl", N_TEST, seed=1)

def generate(batch_rows, bs=16):
    outs = []
    for i in range(0, len(batch_rows), bs):
        chunk = batch_rows[i:i + bs]
        prompts = [tokenizer.apply_chat_template(
            [{"role": "user", "content": build_prompt(r["lang"], r["text"])}],
            tokenize=False, add_generation_prompt=True) for r in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        gen = model.generate(**enc, max_new_tokens=160, do_sample=False)
        outs += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return outs

raw = generate(test_rows)
preds = []
for r, s in zip(test_rows, raw):
    d = parse_json_safe(s) or {}
    comps = [c for c in d.get("complaints", []) if isinstance(c, dict) and c.get("symptom") in SYMPTOM_LIST]
    preds.append({"age_years": d.get("age_years"), "complaints": comps})
valid_json = sum(parse_json_safe(s) is not None for s in raw) / len(raw)
res = score(test_rows, preds)
print(table(res)); print(f"valid JSON: {valid_json:.1%}")
json.dump({"results": res, "valid_json": valid_json, "model": MODEL, "n_train": N_TRAIN},
          open("test_report.json", "w"), indent=1)
bad = [(r["text"], r["target"], p) for r, p in zip(test_rows, preds) if p != {"age_years": r["target"]["age_years"], "complaints": r["target"]["complaints"]}][:5]
for b in bad: print("MISS:", b)

# %% 9. Export a CPU model (GGUF q4) for the clinic laptop - best for the backend
try:
    model.save_pretrained_gguf(f"{OUT}/gguf", tokenizer, quantization_method="q4_k_m")
    ggufs = [g for g in glob.glob(f"{OUT}/gguf*/**/*.gguf", recursive=True) + glob.glob("*.gguf") if "mmproj" not in g]
    print("GGUF:", ggufs)
except Exception as e:
    ggufs = []; print("GGUF export failed (adapter zip is still saved):", e)

# %% 10. Download weights
from google.colab import files
files.download("phc_lora.zip"); files.download("test_report.json")
for g in ggufs[:1]:
    files.download(g)
# Optional: save to Google Drive instead -> from google.colab import drive; drive.mount('/content/drive'); shutil.copy("phc_lora.zip","/content/drive/MyDrive/")

# %% [markdown]
# ## Use in the Django backend
# * GGUF (CPU, recommended): `pip install llama-cpp-python` then `LLM_MODEL=/path/model.gguf python manage.py runserver`
# * LoRA zip (GPU): unzip, `pip install peft transformers`, `LLM_MODEL=/path/phc_lora_folder`
# `phc_core/predict.py` loads either and falls back to the rule baseline if output is invalid.
