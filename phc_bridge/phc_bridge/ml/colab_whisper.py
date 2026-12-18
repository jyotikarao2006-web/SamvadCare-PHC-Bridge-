# %% [markdown]
# # PHC Bridge - fine-tune Whisper for 6 Indian languages (Colab) - v2, crash-safe
# **Runtime > Change runtime type > T4 GPU.** Open this `.ipynb` directly (File > Upload notebook) - don't copy cells by hand.
#
# * Data: Google **FLEURS** (public, real speech) for hi, bn, mr, ta, te, kn. Audio is **saved to disk, not held in RAM**.
# * **Restart-safe:** downloads are cached, checkpoints are saved every 500 steps and resumed automatically.
#   If the kernel restarts: run cell 2 and cell 3 again, then continue from the cell you were on.
# * Output: CTranslate2 model for your Django backend + Hugging Face model on Google Drive, with WER/CER before vs after.

# %% 1. Install (tiny - nothing that disturbs Colab's core libraries)
import os
os.system("pip install -q jiwer")

# %% 2. Config (edit here) - run this cell again after any restart
MODEL = "openai/whisper-small"      # CPU-friendly for the clinic laptop
LANGS = {"hi": ("hi_in", "hindi"), "bn": ("bn_in", "bengali"), "mr": ("mr_in", "marathi"),
         "ta": ("ta_in", "tamil"), "te": ("te_in", "telugu"), "kn": ("kn_in", "kannada")}
N_TRAIN_PER_LANG = 1500   # try 300 first for a quick smoke test (about 10 minutes)
N_TEST_PER_LANG  = 100
MAX_STEPS = 2000
BATCH, GRAD_ACC, LR = 16, 1, 1e-5   # CUDA out-of-memory? -> BATCH=8, GRAD_ACC=2
SAVE_TO_DRIVE = True
OUT, DATA, CKPT = "/content/phc_whisper", "/content/phc_data", "/content/ckpt"

import psutil
def ram(tag=""):
    m = psutil.virtual_memory(); print(f"[RAM {tag}] {m.used/1e9:.1f} / {m.total/1e9:.1f} GB")

if SAVE_TO_DRIVE:
    try:
        from google.colab import drive
        drive.mount("/content/drive"); OUT = "/content/drive/MyDrive/phc_whisper"
    except Exception as e:
        print("Drive not mounted, saving to the Colab disk instead:", e)
for d in (OUT, DATA, CKPT): os.makedirs(d, exist_ok=True)
print("saving to", OUT); ram("start")

# %% 3. Prepare data ON DISK (cached - safe to re-run after a restart)
import io, json, random, numpy as np, soundfile as sf, librosa, torch
from datasets import load_dataset, Audio
SR = 16000

def prepare(lang, split, n):
    mpath = f"{DATA}/{lang}_{split}.jsonl"
    if os.path.exists(mpath):
        rows = [json.loads(l) for l in open(mpath, encoding="utf-8")]
        if len(rows) >= n: print(lang, split, "cached", n); return rows[:n]
    folder = f"{DATA}/{lang}_{split}"; os.makedirs(folder, exist_ok=True); rows = []
    ds = load_dataset("google/fleurs", LANGS[lang][0], split=split, streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))
    if split == "train": ds = ds.shuffle(seed=0, buffer_size=200)
    for ex in ds:
        if len(rows) >= n: break
        text, raw = ex["raw_transcription"].strip(), ex["audio"]["bytes"]
        if not text or raw is None: continue
        info = sf.info(io.BytesIO(raw))
        if info.duration > 30: continue
        path = f"{folder}/{len(rows):05d}.wav"
        if info.samplerate == SR and info.channels == 1:
            with open(path, "wb") as f: f.write(raw)
        else:
            a, sr = sf.read(io.BytesIO(raw), dtype="float32")
            a = a.mean(1) if a.ndim > 1 else a
            if sr != SR: a = librosa.resample(a, orig_sr=sr, target_sr=SR)
            sf.write(path, a, SR)
        rows.append({"path": path, "text": text, "lang": lang})
    with open(mpath, "w", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(lang, split, len(rows)); return rows

def load_audio(path):
    a, sr = sf.read(path, dtype="float32")
    a = a.mean(1) if a.ndim > 1 else a
    return a if sr == SR else librosa.resample(a, orig_sr=sr, target_sr=SR)

train_rows, test_by_lang = [], {}
for lang in LANGS:
    train_rows += prepare(lang, "train", N_TRAIN_PER_LANG)
    test_by_lang[lang] = prepare(lang, "test", N_TEST_PER_LANG); ram(lang)

# %% 3b. OPTIONAL domain data (clinic sentences read aloud by your team)
# domain.zip = manifest.jsonl {"audio":"clips/a1.wav","text":"<exact sentence>","lang":"mr"} + wav files.
# Upload domain.zip to /content BEFORE running this cell. Rows are repeated x3 (paths only, no RAM cost).
if os.path.exists("domain.zip"):
    os.system("unzip -q -o domain.zip -d domain")
    extra = []
    for line in open("domain/manifest.jsonl", encoding="utf-8"):
        r = json.loads(line); extra.append({"path": os.path.join("domain", r["audio"]), "text": r["text"], "lang": r["lang"]})
    train_rows += extra * 3; print("domain rows added:", len(extra))
random.Random(0).shuffle(train_rows); print("total train rows:", len(train_rows)); ram("data ready")

# %% 4. Model, tokenizer, collator
from transformers import WhisperProcessor, WhisperForConditionalGeneration, Seq2SeqTrainer, Seq2SeqTrainingArguments
processor = WhisperProcessor.from_pretrained(MODEL); tok = processor.tokenizer
model = WhisperForConditionalGeneration.from_pretrained(MODEL)
model.generation_config.language = None; model.generation_config.task = None
model.generation_config.forced_decoder_ids = None
model.config.forced_decoder_ids = None; model.config.suppress_tokens = []

def encode(text, lang):  # per-example language token
    tok.set_prefix_tokens(language=LANGS[lang][1], task="transcribe")
    return tok(text).input_ids

train_rows = [dict(r, labels=encode(r["text"], r["lang"])) for r in train_rows]
train_rows = [r for r in train_rows if len(r["labels"]) <= 440]

class DS(torch.utils.data.Dataset):
    def __init__(self, rows): self.rows = rows
    def __len__(self): return len(self.rows)
    def __getitem__(self, i): return self.rows[i]

def collate(feats):
    batch = processor.feature_extractor([load_audio(f["path"]) for f in feats], sampling_rate=SR, return_tensors="pt")
    lab = tok.pad({"input_ids": [f["labels"] for f in feats]}, return_tensors="pt")
    labels = lab["input_ids"].masked_fill(lab["attention_mask"].ne(1), -100)
    if (labels[:, 0] == model.config.decoder_start_token_id).all(): labels = labels[:, 1:]
    batch["labels"] = labels
    return batch
ram("model loaded")

# %% 5. Evaluation helper (WER + CER on real held-out speech) + baseline (cached)
import jiwer, time, transformers
from transformers.models.whisper.english_normalizer import BasicTextNormalizer
transformers.logging.set_verbosity_error()   # hides the harmless max_new_tokens warnings
norm = BasicTextNormalizer(); EB = 32        # eval batch size

def evaluate(m, n):
    m.eval(); m.to("cuda"); res = {}
    for lang, rows in test_by_lang.items():
        refs, hyps = [], []
        t0 = time.time()
        for i in range(0, min(n, len(rows)), EB):
            chunk = rows[i:min(i + EB, n)]
            f = processor.feature_extractor([load_audio(r["path"]) for r in chunk], sampling_rate=SR,
                                            return_tensors="pt").input_features.to("cuda")
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                ids = m.generate(input_features=f, language=LANGS[lang][1], task="transcribe", max_new_tokens=200)
            hyps += tok.batch_decode(ids, skip_special_tokens=True); refs += [r["text"] for r in chunk]
        R, H = [norm(x) for x in refs], [norm(x) for x in hyps]
        res[lang] = {"WER": jiwer.wer(R, H), "CER": jiwer.cer(R, H), "n": len(R)}
        print(f"  {lang} done in {time.time()-t0:.0f}s", flush=True)
    torch.cuda.empty_cache(); return res

def show(title, res):
    print(title); print(f"{'lang':5}{'WER':>8}{'CER':>8}{'n':>6}")
    for l, m in res.items(): print(f"{l:5}{m['WER']:8.3f}{m['CER']:8.3f}{m['n']:6d}")
    print(f"{'AVG':5}{np.mean([m['WER'] for m in res.values()]):8.3f}{np.mean([m['CER'] for m in res.values()]):8.3f}")

bpath = f"{OUT}/before.json"
if os.path.exists(bpath): before = json.load(open(bpath))
else:
    before = evaluate(model, N_TEST_PER_LANG); json.dump(before, open(bpath, "w"))
show("BEFORE fine-tuning (pretrained):", before); ram("baseline done")

# %% 6. Train (checkpoints every 500 steps; auto-resumes after a restart)
from transformers.trainer_utils import get_last_checkpoint
args = Seq2SeqTrainingArguments(
    output_dir=CKPT, per_device_train_batch_size=BATCH, gradient_accumulation_steps=GRAD_ACC,
    learning_rate=LR, warmup_steps=100, max_steps=MAX_STEPS, gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False}, fp16=torch.cuda.is_available(),
    logging_steps=25, save_strategy="steps", save_steps=500, save_total_limit=1,
    report_to="none", remove_unused_columns=False, label_names=["labels"],
    dataloader_num_workers=2, weight_decay=0.01, seed=3407)
trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=DS(train_rows),
                         data_collator=collate, processing_class=processor)
model.config.use_cache = False
last = get_last_checkpoint(CKPT) if os.path.isdir(CKPT) else None
print("resuming from", last) if last else print("starting fresh")
trainer.train(resume_from_checkpoint=last)

# %% 7. Save the Hugging Face model FIRST
model.config.use_cache = True
model.save_pretrained(f"{OUT}/hf"); processor.save_pretrained(f"{OUT}/hf")
print("saved:", os.listdir(f"{OUT}/hf"))

# %% 8. Test after training
model.gradient_checkpointing_disable(); model.config.use_cache = True   # much faster generation
after = evaluate(model, N_TEST_PER_LANG); show("AFTER fine-tuning:", after)
json.dump({"model": MODEL, "steps": MAX_STEPS, "before": before, "after": after},
          open(f"{OUT}/whisper_report.json", "w"), indent=1)

# %% 9. Convert for the backend (faster-whisper / CTranslate2 int8) - shows real errors
import subprocess, sys, shutil
assert os.path.exists(f"{OUT}/hf/model.safetensors"), "HF model missing - run cell 7 first"
print("HF files:", os.listdir(f"{OUT}/hf"))
def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    print("exit", r.returncode, "|", " ".join(cmd[:4])); print((r.stdout + r.stderr)[-1500:]); return r.returncode
run([sys.executable, "-m", "pip", "install", "-q", "ctranslate2", "faster-whisper"])
CT2 = "/content/ct2_int8"; shutil.rmtree(CT2, ignore_errors=True)
rc = run([sys.executable, "-m", "ctranslate2.converters.transformers", "--model", f"{OUT}/hf",
          "--output_dir", CT2, "--quantization", "int8", "--force"])
if rc == 0:
    for f in ("tokenizer.json", "preprocessor_config.json", "vocab.json", "merges.txt"):  # files faster-whisper needs
        if os.path.exists(f"{OUT}/hf/{f}"): shutil.copy(f"{OUT}/hf/{f}", CT2)
    shutil.rmtree(f"{OUT}/ct2_int8", ignore_errors=True); shutil.copytree(CT2, f"{OUT}/ct2_int8")
    print("ct2 files:", os.listdir(f"{OUT}/ct2_int8"))
else:
    print("Conversion failed. Your HF model in", f"{OUT}/hf", "still works in the backend (see README: ASR_MODEL=<hf folder>).")

# %% 10. Verify the backend format on CPU (like the clinic laptop)
import time
from faster_whisper import WhisperModel
fw = WhisperModel("/content/ct2_int8", device="cpu", compute_type="int8")
for lang in LANGS:
    r = test_by_lang[lang][0]
    audio = load_audio(r["path"])   # pass the waveform directly: avoids Colab's mismatched PyAV (av) library
    t0 = time.time(); segs, _ = fw.transcribe(audio, language=lang, beam_size=5)
    print(f"[{lang}] {time.time()-t0:.1f}s CPU\n  REF: {r['text']}\n  HYP: {' '.join(s.text for s in segs)}")

# %% 11. Download
import shutil
from google.colab import files
shutil.make_archive("/content/phc_whisper_ct2", "zip", "/content/ct2_int8")
files.download("/content/phc_whisper_ct2.zip"); files.download(f"{OUT}/whisper_report.json")
print("Everything is also in Google Drive:", OUT)

# %% [markdown]
# ## Use in the Django backend
# 1. Unzip `phc_whisper_ct2.zip` on the clinic laptop, e.g. `C:/phc/whisper_ct2`.
# 2. `pip install faster-whisper`
# 3. Start with `ASR_MODEL=C:/phc/whisper_ct2` - `clinic/services.py` loads it and passes the patient's language.
# (If conversion failed, zip the `hf` folder from Drive instead and point `ASR_MODEL` at it: the backend also loads Hugging Face folders; needs `pip install transformers torch` and ffmpeg.)
#
# FLEURS is read speech; noisy rural speech will score worse, so keep a small real test set of your own.
