"""Fine-tune Whisper large-v3 with Unsloth LoRA on Indic speech (6 languages).

DATA (pick any / combine):
  * ai4bharat/IndicVoices  (gated: accept terms on HF + `huggingface-cli login`)
  * Kathbath / Shrutilipi / Vistaar-train (AI4Bharat)  -> see README
  * YOUR OWN domain audio: --manifest my.jsonl  rows {"audio": "x.wav", "text": "...", "lang": "mr"}
    (team members reading data/asr_prompts.csv aloud; noisy PHC-like recordings)
IMPORTANT: check the dataset card for the exact audio/text column names and edit COLS.

python ml/train_whisper_unsloth.py --per-lang 1000 --manifest my.jsonl --max-steps 800
Based on the official Unsloth Whisper notebook; verify API names against it.
"""
import argparse, json, random, sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from unsloth import FastModel
import torch, jiwer, librosa
from datasets import load_dataset
from transformers import (WhisperForConditionalGeneration, Seq2SeqTrainer,
                          Seq2SeqTrainingArguments)
from phc_core.lexicon import LANGS, WHISPER_NAME

IV_NAME = {"hi": "hindi", "bn": "bengali", "mr": "marathi", "ta": "tamil",
           "te": "telugu", "kn": "kannada"}
COLS = {"audio": "audio_filepath", "text": "text"}  # <- verify on dataset card
SR = 16000

ap = argparse.ArgumentParser()
ap.add_argument("--per-lang", type=int, default=1000)
ap.add_argument("--manifest")
ap.add_argument("--max-steps", type=int, default=800)
ap.add_argument("--model", default="unsloth/whisper-large-v3")
a = ap.parse_args()


def collect():
    items = []
    for lang in LANGS:
        ds = load_dataset("ai4bharat/IndicVoices", IV_NAME[lang], split="train", streaming=True)
        for i, ex in enumerate(ds):
            if i >= a.per_lang:
                break
            au = ex[COLS["audio"]]
            items.append({"array": au["array"], "sr": au["sampling_rate"],
                          "text": ex[COLS["text"]], "lang": lang})
    if a.manifest:  # own domain data, oversampled x3
        for line in open(a.manifest, encoding="utf-8"):
            r = json.loads(line)
            arr, _ = librosa.load(r["audio"], sr=SR)
            items += [{"array": arr, "sr": SR, "text": r["text"], "lang": r["lang"]}] * 3
    random.Random(0).shuffle(items)
    return items


items = collect()
split = int(len(items) * 0.95)
train_items, test_items = items[:split], items[split:]

model, processor = FastModel.from_pretrained(
    a.model, dtype=None, load_in_4bit=False, auto_model=WhisperForConditionalGeneration,
    whisper_language="Hindi", whisper_task="transcribe")
model = FastModel.get_peft_model(
    model, r=64, target_modules=["q_proj", "v_proj"], lora_alpha=64, lora_dropout=0,
    bias="none", use_gradient_checkpointing="unsloth", random_state=3407, task_type=None)
model.generation_config.forced_decoder_ids = None


class Speech(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        arr = r["array"] if r["sr"] == SR else librosa.resample(r["array"], orig_sr=r["sr"], target_sr=SR)
        feats = processor.feature_extractor(arr, sampling_rate=SR).input_features[0]
        processor.tokenizer.set_prefix_tokens(language=WHISPER_NAME[r["lang"]], task="transcribe")
        return {"input_features": feats, "labels": processor.tokenizer(r["text"]).input_ids}


@dataclass
class Collator:
    processor: Any

    def __call__(self, feats):
        batch = self.processor.feature_extractor.pad(
            [{"input_features": f["input_features"]} for f in feats], return_tensors="pt")
        lab = self.processor.tokenizer.pad([{"input_ids": f["labels"]} for f in feats],
                                           return_tensors="pt")
        labels = lab["input_ids"].masked_fill(lab.attention_mask.ne(1), -100)
        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().item():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch


trainer = Seq2SeqTrainer(
    model=model, train_dataset=Speech(train_items), data_collator=Collator(processor),
    processing_class=processor.feature_extractor,
    args=Seq2SeqTrainingArguments(
        per_device_train_batch_size=2, gradient_accumulation_steps=4, warmup_steps=20,
        max_steps=a.max_steps, learning_rate=1e-4, logging_steps=10, optim="adamw_8bit",
        fp16=not torch.cuda.is_bf16_supported(), bf16=torch.cuda.is_bf16_supported(),
        weight_decay=0.01, lr_scheduler_type="linear", seed=3407, output_dir="outputs/whisper",
        report_to="none", remove_unused_columns=False, label_names=["labels"]))
trainer.train()

# ---- per-language WER on held-out audio (target: <= 10% => ~90% word accuracy)
FastModel.for_inference(model)
errs = {l: ([], []) for l in LANGS}
for r in test_items:
    arr = r["array"] if r["sr"] == SR else librosa.resample(r["array"], orig_sr=r["sr"], target_sr=SR)
    x = processor.feature_extractor(arr, sampling_rate=SR, return_tensors="pt").input_features.to("cuda")
    out = model.generate(input_features=x, language=WHISPER_NAME[r["lang"]], task="transcribe", max_new_tokens=225)
    errs[r["lang"]][0].append(r["text"])
    errs[r["lang"]][1].append(processor.tokenizer.batch_decode(out, skip_special_tokens=True)[0])
for l, (ref, hyp) in errs.items():
    if ref:
        print(l, "WER %.3f" % jiwer.wer(ref, hyp))
model.save_pretrained_merged("outputs/whisper_merged", processor, save_method="merged_16bit")
