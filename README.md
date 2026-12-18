# SamvadCare (PHC Bridge)

**An offline-first, privacy-preserving, two-way clinical interpreter and decision-support system for Indian Primary Health Centres (PHCs).**

SamvadCare bridges the language gap between English-speaking doctors and rural patients in **six Indian languages**: Hindi (`hi`), Bengali (`bn`), Marathi (`mr`), Tamil (`ta`), Telugu (`te`) and Kannada (`kn`). The core AI runs **entirely on a standard clinic laptop** (CPU-friendly, no cloud API needed), so patient voice and clinical notes never leave the clinic.

> ⚠️ **Disclaimer:** SamvadCare is a research / decision-support prototype. It is **not** a certified medical device. All translations, triage banners and prescriptions must be verified by a qualified clinician. Native-speaker and pharmacist review is required before any real clinical deployment (see [Limitations](#limitations--roadmap)).

---

## Table of Contents

- [Key Features](#key-features)
- [How It Works](#how-it-works)
- [Architecture](#architecture)
- [Models](#models)
- [Safety-Critical Design](#safety-critical-design)
- [Security & Privacy](#security--privacy)
- [Quick Start](#quick-start)
- [Configuration](#configuration)
- [Training & Evaluation](#training--evaluation)
- [Results](#results)
- [Testing](#testing)
- [Limitations & Roadmap](#limitations--roadmap)
- [License](#license)

---

## Key Features

- 🎙️ **Local speech-to-text** with a fine-tuned Whisper model (CTranslate2 int8) for all 6 languages
- 🔁 **Two-way translation** with a direction-aware engine cascade (IndicTrans2 / NLLB-200 / Ollama Gemma) and a Unicode script sanity guard
- 🧠 **Structured symptom extraction** (age, symptoms, duration) with a fine-tuned Gemma 3 4B, falling back to deterministic rules if the LLM is unavailable
- 🚦 **Deterministic RED / YELLOW / GREEN triage**, never delegated to the LLM, with human-readable reasons
- 🖥️ **Separate Patient Screen** showing large-text replies in the patient's language, with browser TTS (offline first) and gTTS fallback
- 💊 **Prescriptions from a fixed, pharmacist-reviewable phrasebook** (dosing is never machine-translated)
- 📄 **Bilingual PDF prescriptions** with bundled Noto Sans Indic fonts
- 📱 **Consent-gated SMS delivery** (Fast2SMS → Twilio → device `sms:` link)
- 🔒 **Per-doctor data isolation**, login lockout, session timeout, forced first-login password change
- 🧑‍⚕️ **Human-in-the-loop controls**: review voice before send, inline message editing, quick symptom chips

---

## How It Works

1. **Patient speaks** (or taps a symptom chip) in any of the 6 languages.
2. The browser converts audio to **16 kHz mono WAV**, and the local **fine-tuned Whisper** (`phc_whisper_ct2`) transcribes it.
3. In parallel:
   - The **translation cascade** produces English for the doctor.
   - **phc-gemma** extracts structured clinical JSON, and **deterministic rules** compute the triage level and an English clinical note.
4. **Doctor replies in English**, which is translated to the patient's language, shown in large text on the **Patient Screen**, and spoken aloud.
5. **Prescription**: the doctor fills a structured form, dosing text comes from a fixed phrasebook, a **bilingual PDF** is generated, and it is sent by SMS **only if the patient has consented**.

---

## Architecture

| Layer | Key Files | Responsibility |
|---|---|---|
| **Shared Clinical Core** | `lexicon.py`, `predict.py`, `phrases.py`, `metrics.py` | 6-language lexicon (16 symptoms), ASR text cleaning, deterministic triage, LLM loader (Ollama / GGUF / HF LoRA) with rule fallback, prescription phrasebook, evaluation scoring |
| **AI Inference & Consultation Backend** | `services.py`, `views.py`, `models.py`, `urls.py` | Audio decoding and 85 Hz hum filtering, Whisper ASR, clinical prompt priming, direction-aware MT cascade with script guard, parallel translate + extract, async sidebar polling, consultation / patient / Rx CRUD, auth |
| **PDF, SMS, Health, Security** | `pdf.py`, `notify.py`, `health.py`, `middleware.py`, `apps.py` | WeasyPrint / headless Edge-Chrome PDFs, SMS delivery, `/system/` diagnostics page, forced password-change middleware, SQLite WAL mode |
| **Frontend** | `consultation.html`, `patient_screen.html`, `prescription_pdf.html`, `chat.js`, `patient.js` | In-browser 16 kHz WAV conversion, "Review voice before send" bar, symptom / doctor chips, inline editing, 4-second Patient Screen polling, Web Speech TTS |
| **ML Training & Evaluation** | `make_dataset.py`, `colab_train_test.py`, `train_llm_unsloth.py`, `colab_whisper.py`, `train_whisper_unsloth.py`, `evaluate.py` | Synthetic dataset generator, Unsloth QLoRA fine-tuning of Gemma 3 4B → GGUF, Whisper-small fine-tuning on FLEURS → CTranslate2, F1 / WER / triage evaluation |
| **Deployment & Config** | `Dockerfile`, `docker-compose.yml`, `entrypoint.sh`, `setup.bat`, `start.bat`, `settings.py` | One-click Windows installer, containerized stack (Ollama + ollama-init + Gunicorn/WhiteNoise web) |

**Stack:** Django · SQLite (WAL) · vanilla JavaScript · faster-whisper · Ollama · Hugging Face Transformers · WeasyPrint

---

## Models

### Speech-to-Text: fine-tuned `whisper-small` → CTranslate2 int8

- **Base:** `openai/whisper-small` (chosen over `large-v3` for CPU speed on clinic laptops)
- **Data:** Google FLEURS, all 6 languages (1,500 train + 100 test clips per language, ≤30 s, 16 kHz mono), with optional 3× oversampling of clinic-recorded domain audio (`domain.zip` / `asr_prompts.csv`)
- **Training:** 2,000 steps, lr `1e-5`, batch size 16, FP16 + gradient checkpointing on a Colab T4
- **Deployed size:** `model.bin` ≈ **236.7 MB** (int8), runs on CPU
- **Clinic-noise handling** (`services.py`): 4th-order Butterworth 85 Hz high-pass filter (fan/AC hum), RMS normalization of quiet speech, Silero VAD (auto-retry without VAD), `condition_on_previous_text` disabled and `hallucination_silence_threshold=1.0` to stop repeat loops
- **Clinical prompt priming:** all 16 symptom phrases plus age and duration patterns are injected as Whisper's `initial_prompt` in the patient's language
- **Phonetic repair** (`lexicon.py`): collapses repeated words, normalizes Indic digits (३, ৩, ౩ → 3), fuzzy-repairs near-matches (`SequenceMatcher ≥ 0.80`), and optionally uses phc-gemma for repair only when no lexicon symptom matched, guarded by Unicode script checks

### Symptom Extraction: fine-tuned Gemma 3 4B (Q4_K_M GGUF via Ollama)

- **Base:** `unsloth/gemma-3-4b-it`, 4-bit QLoRA via Unsloth on a Colab T4
- **QLoRA config:** `r=16`, `lora_alpha=16`, vision layers frozen, attention + MLP fine-tuned, `train_on_responses_only`, 24,000 training rows, 1 epoch, lr `2e-4`, `adamw_8bit`
- **Export:** Q4_K_M GGUF (≈ **2.37 GB**), registered in Ollama as `phc-gemma` (temperature 0, `keep_alive: 30m`)
- **Dataset:** **150,234** synthetic multilingual utterances (`--per-lang 25039 × 6`) with gold JSON (`age_years`, `complaints[{symptom, duration_days}]`)
  - **Leakage-free splits:** deterministic `MD5(text) % 100` on unique strings (`<10` test, `10–19` val, `20–99` train)
  - **Simulated ASR noise:** clause shuffling, punctuation drops, 25% native Indic digits, 8% character drops
- **Schema safety:** `clean()` in `predict.py` strips any symptom outside the 16 allowed labels and validates types. On JSON or Ollama failure it falls back to `rule_predict()`.

### Translation cascade

| Direction | Engine order | Rationale |
|---|---|---|
| Patient → Doctor (Indic → EN) | IndicTrans2 → NLLB-200 → Ollama | Noisy ASR can make generative LLMs invent causes or narrative; encoder-decoder NMT stays grounded to the source |
| Doctor → Patient (EN → Indic) | IndicTrans2 → Ollama → NLLB-200 | Doctor text is clean English, and Gemma gives more natural conversational Indic (prompted not to alter numbers or dosages) |

Every output passes `_is_valid_translation()`, a **Unicode script guard** that checks for target-script characters and rejects foreign scripts or echoed English. A failed engine triggers the next one automatically. IndicTrans2 is optional: if `IndicTransToolkit` isn't installed, it is skipped once and the cascade continues with NLLB-200 (`facebook/nllb-200-distilled-600M`, loaded with `local_files_only=True` by default).

---

## Safety-Critical Design

### Deterministic triage (never left to the LLM)

| Level | Action | Triggers |
|---|---|---|
| 🔴 **RED** | Refer immediately / call 108 | chest pain, breathlessness, seizure, bleeding |
| 🟡 **YELLOW** | See Medical Officer today | child < 5 y with fever / diarrhoea / vomiting / cough; adult ≥ 60 y with any acute complaint; vomiting + diarrhoea together; dizziness; fever ≥ 3 days |
| 🟢 **GREEN** | Routine OPD | no red or yellow flags |

Complaints are merged across all patient messages in a visit (keeping the maximum duration per symptom) and triage is recomputed whenever a message is added or edited.

### Prescriptions are not machine-translated

Frequencies (OD, BD, TDS, HS, SOS), food timing, duration units and headers come from a **static phrasebook** (`phrases.py`) in all 6 languages plus English. Only optional free-text advice uses MT, and the doctor can review and edit `advice_local` before saving. Every screen and PDF carries a clinical verification disclaimer.

### Human-in-the-loop

- **Review voice before send:** transcribe without saving, then play back, hear via TTS, or edit
- **Inline edit:** editing a patient message re-translates, re-extracts and recalculates triage
- **Quick symptom chips:** tap common symptoms in the patient's language when noise is extreme

---

## Security & Privacy

- **Per-doctor isolation:** all queries are scoped to the logged-in doctor, and audio files and doctor certificates are served via authenticated views (other doctors get `404`)
- **Login lockout:** 5 failures → 10-minute lock (per email + IP)
- **Sessions:** 30-minute sliding inactivity timeout, expire on browser close
- **Forced first-login password change** (`ForcePasswordChangeMiddleware`)
- **Forgot-password OTP:** 6-digit `secrets.randbelow`, stored as a salted SHA-256 hash, `hmac.compare_digest`, 10-minute TTL, max 5 attempts
- **Uploads:** magic-byte verification for JPG / PNG / WEBP / PDF; 15 MB audio cap
- **SMS consent gate:** blocked unless `Patient.consent_messages` is true; Indian mobile validation (`[6-9]\d{9}` → `+91…`); every attempt logged in `Delivery`
- **SQLite WAL + 30 s `busy_timeout`** so background extraction never causes `database is locked`
- **Local-first:** speech, translation and extraction run on the clinic machine. Only optional gTTS, Fast2SMS / Twilio and SMTP need internet.

> 🔑 **Never commit `phc.env`.** It holds credentials (e.g. SMTP, SMS API keys). Make sure it is listed in `.gitignore`, and rotate any secret that has ever been exposed.

---

## Quick Start

### Option A: Windows (one-click)

```bat
setup.bat
start.bat
```

Then open **http://127.0.0.1:8001**.

### Option B: Docker

```bash
docker compose up --build
```

Then open **http://127.0.0.1:8081**. The stack starts `ollama`, `ollama-init` (registers `phc-gemma`) and the Gunicorn + WhiteNoise `web` service.

> The app binds to `localhost` on purpose: browsers only expose microphone access (`getUserMedia`) on secure contexts (`https://` or `localhost`).

### Verify your install

After starting, open **`/system/`** and confirm Whisper, Ollama `phc-gemma`, NLLB-200 and the PDF engine all show **Working**.

### Model files

Place the trained artifacts under `models/`:

```
models/
├── phc_whisper_ct2/            # model.bin, tokenizer.json, vocabulary.json
└── gemma-3-4b-it.Q4_K_M.gguf   # registered in Ollama via Modelfile as `phc-gemma`
```

---

## Configuration

Settings are read from `phc.env` and `settings.py`. Typical options:

| Area | Notes |
|---|---|
| Doctor seeding | `create_doctor` command or Docker env seed; new doctors must change the default password on first login |
| SMS | Fast2SMS and/or Twilio credentials; without them the device `sms:` deep link is used |
| Email / OTP | SMTP settings for forgot-password |
| Translation | `MT_ENGINE` cascade order; NLLB loads offline by default |
| PDF | WeasyPrint (Docker/Linux) with automatic fallback to headless Edge/Chrome (Windows) |

---

## Training & Evaluation

```bash
# 1. Generate the synthetic clinical dataset (deterministic split)
python ml/make_dataset.py --per-lang 25039 --seed 42

# 2. Fine-tune Gemma 3 4B (Colab T4) → Q4_K_M GGUF
#    see colab_train_test.py / train_llm_unsloth.py

# 3. Fine-tune Whisper-small on FLEURS → CTranslate2 int8
#    see colab_whisper.py   (train_whisper_unsloth.py: whisper-large-v3 + IndicVoices LoRA)

# 4. Evaluate
python ml/evaluate.py --model ollama:phc-gemma
```

`make_dataset.py` also writes `data/asr_prompts.csv`, which a clinic team can use to record domain read-alouds without touching real patient data. `colab_whisper.py` can oversample that audio 3×.

---

## Results

### Symptom extraction & triage

| Metric | Rule baseline (n = 14,859) | Fine-tuned Gemma 3 4B (n = 900) |
|---|---|---|
| Valid JSON rate | n/a | 100.0% |
| Symptom F1 | 0.914 | **0.997** |
| Duration accuracy | 0.794 | **0.997** |
| Age accuracy | 0.908 | **1.000** |
| Triage accuracy | 0.880 | **0.999** |
| Exact match | 0.725 | **0.994** |

<details>
<summary>Per-language results, Gemma 3 4B (<code>test_report.json</code>)</summary>

| Language | Symptom F1 | Duration | Age | Triage | Exact Match | n |
|---|---|---|---|---|---|---|
| Bengali | 0.996 | 0.996 | 1.000 | 1.000 | 0.993 | 141 |
| Hindi | 0.997 | 0.997 | 1.000 | 1.000 | 0.993 | 153 |
| Kannada | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 145 |
| Marathi | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 150 |
| Tamil | 0.994 | 0.994 | 1.000 | 0.994 | 0.988 | 166 |
| Telugu | 0.996 | 0.996 | 1.000 | 1.000 | 0.993 | 145 |
| **ALL** | **0.997** | **0.997** | **1.000** | **0.999** | **0.994** | **900** |

</details>

> ⚠️ **Read these numbers honestly.** They are measured on a **synthetic** test set (with simulated ASR noise). Real patients, dialects and out-of-vocabulary phrasing will score lower. The LLM and rule baseline were also evaluated on different test-set sizes (900 vs 14,859 rows). Real-world validation with clinic-recorded audio is future work.

### Speech-to-text: Whisper-small before vs after fine-tuning

Evaluated on 100 held-out real FLEURS clips per language (600 total), with no domain prompting or post-processing. Lower is better.

| Language | Pretrained WER | Fine-tuned WER | Pretrained CER | Fine-tuned CER |
|---|---|---|---|---|
| Hindi | 0.482 | **0.191** | 0.294 | **0.111** |
| Tamil | 0.385 | **0.210** | 0.246 | **0.130** |
| Marathi | 0.719 | **0.290** | 0.469 | **0.191** |
| Kannada | 1.080 | **0.305** | 0.668 | **0.246** |
| Telugu | 1.158 | **0.392** | 0.844 | **0.314** |
| Bengali | 1.036 | **0.424** | 0.918 | **0.324** |
| **6-lang average** | 0.810 | **0.302** | 0.573 | **0.219** |

WER above 1.0 for Kannada, Telugu and Bengali reflects hallucinated or repeated output from the pretrained model on low-resource speech. In live use, the clinical `initial_prompt`, audio DSP and post-ASR repair are applied on top of these raw numbers. Their individual effect has not been benchmarked separately.

---

## Testing

```bash
python manage.py test clinic
```

The suite covers Indic digit normalization, triage rules, ASR typo repair, WAV decoding, SMS gating (Fast2SMS / Twilio / consent), MT script guard, doctor isolation, login lockout, onboarding middleware, upload magic-byte checks and async extraction polling.

**Known issue:** on a Windows venv without `scipy`, `test_clean_audio_filters_hum_and_normalizes_quiet_speech` fails because `_clean_audio()` falls back to a gentler 1st-order NumPy high-pass filter instead of the 4th-order Butterworth. Installing `scipy` resolves it.

---

## Limitations & Roadmap

- **Controlled vocabulary:** 16 primary-care symptoms (abdominal pain, bleeding, body ache, breathlessness, burning urination, chest pain, cough, diarrhoea, dizziness, fever, headache, rash, seizure, sore throat, vomiting, weakness). Extend `lexicon.py` and regenerate data to add more.
- **Synthetic training data for extraction:** real clinical audio needs ethics / IRB approval and patient consent.
- **Clinical review needed:** native-speaker clinicians and a pharmacist must audit colloquial forms and dosing phrasing before real deployment.
- **No encryption at rest:** `db.sqlite3` is not encrypted. Use BitLocker on clinic laptops, or SQLCipher in future.
- **Offline server TTS:** browser `speechSynthesis` works offline if OS Indic voices are installed, but the gTTS fallback needs internet. Replacing it with Meta MMS-TTS (`facebook/mms-tts-*`) would make server voice fully offline.
- **Scaling:** SQLite suits one or a few doctors per clinic. For multi-clinic deployments, switch `DATABASES['default']` to PostgreSQL.

---

## License

_Add your license here (e.g. MIT, Apache-2.0)._

## Acknowledgements

[OpenAI Whisper](https://github.com/openai/whisper) · [faster-whisper / CTranslate2](https://github.com/SYSTRAN/faster-whisper) · [Google FLEURS](https://huggingface.co/datasets/google/fleurs) · [Unsloth](https://github.com/unslothai/unsloth) · [Gemma](https://ai.google.dev/gemma) · [Ollama](https://ollama.com) · [AI4Bharat IndicTrans2](https://github.com/AI4Bharat/IndicTrans2) · [Meta NLLB-200](https://github.com/facebookresearch/fairseq/tree/nllb) · [Google Noto Fonts](https://fonts.google.com/noto)
