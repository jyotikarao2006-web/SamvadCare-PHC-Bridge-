"""Fine-tune a multilingual LLM (Gemma 3) with Unsloth to turn Indic patient text
into structured JSON.  Run on Colab/Kaggle GPU (T4 is enough for 4B in 4-bit).

pip install unsloth datasets trl
python ml/make_dataset.py && python ml/train_llm_unsloth.py
Then:  python ml/evaluate.py --model outputs/llm_merged
Check the current Unsloth Gemma-3 notebook if an API name has changed.
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from unsloth import FastModel
from unsloth.chat_templates import get_chat_template, train_on_responses_only
from datasets import Dataset
from trl import SFTTrainer, SFTConfig
from phc_core.lexicon import build_prompt

MODEL = "unsloth/gemma-3-4b-it"

model, tokenizer = FastModel.from_pretrained(MODEL, max_seq_length=1024, load_in_4bit=True)
model = FastModel.get_peft_model(
    model, finetune_vision_layers=False, finetune_language_layers=True,
    finetune_attention_modules=True, finetune_mlp_modules=True,
    r=16, lora_alpha=16, lora_dropout=0, bias="none", random_state=3407)
tokenizer = get_chat_template(tokenizer, chat_template="gemma-3")


def load(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    texts = []
    for r in rows:
        convo = [{"role": "user", "content": build_prompt(r["lang"], r["text"])},
                 {"role": "assistant", "content": json.dumps(r["target"], ensure_ascii=False)}]
        texts.append(tokenizer.apply_chat_template(convo, tokenize=False).removeprefix("<bos>"))
    return Dataset.from_dict({"text": texts})


trainer = SFTTrainer(
    model=model, tokenizer=tokenizer,
    train_dataset=load("data/train.jsonl"), eval_dataset=load("data/val.jsonl"),
    args=SFTConfig(dataset_text_field="text", per_device_train_batch_size=4,
                   gradient_accumulation_steps=4, warmup_steps=10, num_train_epochs=2,
                   learning_rate=2e-4, logging_steps=20, eval_strategy="steps", eval_steps=200,
                   optim="adamw_8bit", weight_decay=0.01, lr_scheduler_type="linear",
                   seed=3407, report_to="none"))
trainer = train_on_responses_only(trainer, instruction_part="<start_of_turn>user\n",
                                  response_part="<start_of_turn>model\n")
trainer.train()
model.save_pretrained_merged("outputs/llm_merged", tokenizer, save_method="merged_16bit")
print("saved -> outputs/llm_merged")
