# PHC Bridge - two-way doctor-patient interpreter (hi, bn, mr, ta, te, kn)

Patient speaks (any of 6 languages) -> Whisper -> English text + Gemma symptom note + triage for the doctor.
Doctor types/speaks English -> translated to the patient's language -> read on screen or heard.
Prescription -> bilingual PDF -> SMS. Everything stored on this computer (SQLite).

## Windows setup (about 20 minutes, once)
1. Put this folder at **C:\phc_bridge** (a path with no spaces avoids problems).
2. Install Python 3.12 from python.org (tick "Add python.exe to PATH").
3. Copy your trained models into **C:\phc_bridge\models**:  `phc_whisper_ct2` (folder) and `gemma-3-4b-it.Q4_K_M.gguf`.
4. Double-click **setup.bat** (installs everything, asks for the doctor email + name + password).
5. Install **Ollama** (ollama.com), then double-click **setup_gemma.bat**.
6. Double-click **download_translation_model.bat** (one time, ~2.5 GB).
7. Double-click **start.bat** -> sign in -> open the **System** page: every part should say "Working".

## Daily use
Double-click start.bat. Keep its window open. Data lives in web\db.sqlite3 and web\media (back them up).

## Security
Email + password login, lockout after 5 wrong tries, auto sign-out after 30 min, each doctor sees only their own patients,
recordings/PDFs served only to their owner, messages only to patients who consented.
Database is NOT encrypted: turn on BitLocker. SMS sending leaves the computer by nature.

## Before real use
Native speakers must review phc_core\lexicon.py and phc_core\phrases.py (dosing wording: also a pharmacist).
Decision support only. A clinician verifies every note and translation.

## Docker deployment (all-in-one: Django + Whisper + NLLB + WeasyPrint + Ollama)
1. Ensure Docker Desktop is running and `models/` contains `phc_whisper_ct2/` and your Gemma `.gguf`.
2. Build and start the full stack:
   ```bash
   docker compose up --build -d
   ```
3. Create a doctor account (one time):
   ```bash
   docker compose exec web python manage.py create_doctor "doctor@clinic.in" --name "Dr Name"
   ```
   (Or set `DOCTOR_EMAIL`, `DOCTOR_PASSWORD`, `DOCTOR_NAME` before `docker compose up`.)
4. Optional: pre-download the NLLB-200 translation model once (~2.5 GB, cached in `hf_cache`):
   ```bash
   docker compose exec web python /app/tools/download_nllb.py
   ```
5. Open `http://localhost:8001` (use `localhost` so browser microphone access works).
   Persistent clinic data (`db.sqlite3`, `media/`, `.secret_key`) is stored in the `phc_data` Docker volume, and Ollama models in `ollama_data`.
