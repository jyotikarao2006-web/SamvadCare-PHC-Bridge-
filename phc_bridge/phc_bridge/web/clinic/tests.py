import datetime
import io
import json
import tempfile
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from django.contrib.auth import get_user_model
from django.core.cache import cache
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, TransactionTestCase, override_settings
from django.urls import reverse

from phc_core.lexicon import (
    LANGS,
    SYMPTOMS,
    clean_asr_text,
    make_note,
    normalize_digits,
    parse_json_safe,
    rule_predict,
    triage,
)
from phc_core.phrases import SEND_LABEL, how_to_take, summary_text
from phc_core.predict import clean
from . import health, notify, pdf, services
from .models import Consultation, Delivery, DoctorProfile, Message, Patient, Prescription


def _make_wav_bytes(samples: np.ndarray, rate: int = 16000, channels: int = 1, sampwidth: int = 2) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(sampwidth)
        w.setframerate(rate)
        if sampwidth == 1:
            pcm = np.clip((samples * 127.0) + 128.0, 0, 255).astype(np.uint8)
        elif sampwidth == 2:
            pcm = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
        else:
            raise ValueError("Unsupported test sampwidth")
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


class CoreLogicTests(TestCase):
    def test_normalize_digits_indic_scripts(self):
        self.assertEqual(normalize_digits("मुझे ३ दिन से बुखार है"), "मुझे 3 दिन से बुखार है")
        self.assertEqual(normalize_digits("আমার বয়স ৪৫ বছর"), "আমার বয়স 45 বছর")

    def test_rule_predict_extracts_age_symptom_and_duration(self):
        out = rule_predict("मेरी उम्र ४२ साल है। मुझे ३ दिन से बुखार है।", "hi")
        self.assertEqual(out["age_years"], 42)
        self.assertEqual(out["complaints"], [{"symptom": "fever", "duration_days": 3}])

    def test_triage_levels(self):
        lvl, reasons, _ = triage({"age_years": 35, "complaints": [{"symptom": "chest pain", "duration_days": 1}]})
        self.assertEqual(lvl, "RED")
        self.assertTrue(any("chest pain" in r for r in reasons))

        lvl, reasons, _ = triage({"age_years": 4, "complaints": [{"symptom": "cough", "duration_days": 1}]})
        self.assertEqual(lvl, "YELLOW")
        self.assertTrue(any("under 5" in r for r in reasons))

        lvl, _, _ = triage({"age_years": 25, "complaints": [{"symptom": "fever", "duration_days": 3}]})
        self.assertEqual(lvl, "YELLOW")

        lvl, _, _ = triage({"age_years": 25, "complaints": [{"symptom": "vomiting", "duration_days": 1}, {"symptom": "diarrhoea", "duration_days": 1}]})
        self.assertEqual(lvl, "YELLOW")

        lvl, _, _ = triage({"age_years": 28, "complaints": [{"symptom": "headache", "duration_days": 1}]})
        self.assertEqual(lvl, "GREEN")

    def test_parse_json_safe_and_clean_fallback(self):
        parsed = parse_json_safe('Here is JSON:\n{"age_years": 30, "complaints": [{"symptom": "fever", "duration_days": 2}]}')
        self.assertEqual(parsed["age_years"], 30)
        cleaned = clean({"age_years": "bad", "complaints": [{"symptom": "fever", "duration_days": 2}, {"symptom": "unknown", "duration_days": 1}]}, "मुझे बुखार है", "hi")
        self.assertIsNone(cleaned["age_years"])
        self.assertEqual(cleaned["complaints"], [{"symptom": "fever", "duration_days": 2}])
        fallback = clean(None, "मुझे 2 दिन से बुखार है।", "hi")
        self.assertEqual(fallback["complaints"], [{"symptom": "fever", "duration_days": 2}])

    def test_make_note_and_phrases(self):
        note = make_note({"age_years": 30, "complaints": [{"symptom": "fever", "duration_days": 2}]}, sex="F")
        self.assertIn("30 yr female", note)
        self.assertIn("fever x 2 day(s)", note)

        for lang in list(LANGS) + ["en"]:
            line = how_to_take("BD", "after_food", 5, "days", lang)
            self.assertTrue(line)
            msg = summary_text(
                [{"medicine": "Paracetamol", "dose": "500 mg", "frequency": "BD", "timing": "after_food", "duration_value": 5, "duration_unit": "days"}],
                lang,
                "Rao",
                follow_up=datetime.date(2026, 12, 10),
                advice_local="Drink water",
            )
            self.assertIn("Paracetamol 500 mg", msg)
            self.assertIn("10-12-2026", msg)

    def test_clean_asr_text_repairs_phonetic_typos_and_noise_loops(self):
        self.assertEqual(clean_asr_text("मुझे ३ दिन से बुकार है", "hi"), "मुझे 3 दिन से बुखार है")
        self.assertEqual(clean_asr_text("मला चातीत दुखत आहे", "mr"), "मला छातीत दुखत आहे")
        self.assertEqual(clean_asr_text("हलो हलो हलो हलो मुझे खांसी है", "hi"), "हलो मुझे खांसी है")
        # Different symptom should not be altered into another symptom
        self.assertEqual(clean_asr_text("मुझे हल्की खांसी है", "hi"), "मुझे हल्की खांसी है")


class ServicesAndNotifyTests(TestCase):
    def test_load_wav_mono_16k_stereo_and_non_wav(self):
        with tempfile.TemporaryDirectory() as d:
            p16 = Path(d) / "test16.wav"
            samples = np.array([0.0, 0.5, -0.5, 0.25], dtype=np.float32)
            p16.write_bytes(_make_wav_bytes(samples, rate=16000, channels=1, sampwidth=2))
            arr = services._load_wav(str(p16))
            self.assertIsNotNone(arr)
            self.assertEqual(arr.dtype, np.float32)
            self.assertEqual(len(arr), 4)
            self.assertAlmostEqual(float(arr[1]), 0.5, places=3)

            # Stereo 48 kHz WAV should downmix to mono and resample to 16 kHz
            p48 = Path(d) / "test48_stereo.wav"
            stereo = np.column_stack([np.ones(480, dtype=np.float32) * 0.4, np.zeros(480, dtype=np.float32)]).reshape(-1)
            p48.write_bytes(_make_wav_bytes(stereo, rate=48000, channels=2, sampwidth=2))
            arr2 = services._load_wav(str(p48))
            self.assertIsNotNone(arr2)
            self.assertEqual(len(arr2), 160)
            self.assertAlmostEqual(float(arr2.mean()), 0.2, places=3)

            # Non-WAV file returns None so _decode_av can handle it
            bad = Path(d) / "not_a_wav.webm"
            bad.write_bytes(b"OggS\x00\x02not-wav")
            self.assertIsNone(services._load_wav(str(bad)))

    def test_transcribe_uses_load_wav_with_mocked_whisper(self):
        captured = {}

        class FakeWhisper:
            def transcribe(self, src, language=None, beam_size=5, vad_filter=True, **kwargs):
                captured["src"] = src
                captured["language"] = language
                captured["beam_size"] = beam_size
                captured["initial_prompt"] = kwargs.get("initial_prompt")
                return [SimpleNamespace(text="मला ताप आहे")], None

        with tempfile.TemporaryDirectory() as d:
            wav_path = Path(d) / "speech.wav"
            wav_path.write_bytes(_make_wav_bytes(np.zeros(1600, dtype=np.float32)))
            with patch.object(services, "_asr", return_value=("fw", FakeWhisper())):
                text = services.transcribe(str(wav_path), "mr")
        self.assertEqual(text, "मला ताप आहे")
        self.assertEqual(captured["language"], "mr")
        self.assertEqual(captured["beam_size"], 5)
        self.assertIn("ताप आहे", captured["initial_prompt"])
        self.assertIsInstance(captured["src"], np.ndarray)
        self.assertEqual(captured["src"].dtype, np.float32)

    def test_clean_audio_filters_hum_and_normalizes_quiet_speech(self):
        t = np.arange(16000, dtype=np.float32) / 16000.0
        # 40 Hz fan hum (amplitude 0.3) + quiet 400 Hz speech tone (amplitude 0.05)
        hum = 0.30 * np.sin(2.0 * np.pi * 40.0 * t)
        voice = 0.05 * np.sin(2.0 * np.pi * 400.0 * t)
        cleaned = services._clean_audio(hum + voice, rate=16000)
        self.assertEqual(cleaned.dtype, np.float32)
        # Quiet voice + filtered hum should be safely normalized without clipping
        self.assertLessEqual(float(np.max(np.abs(cleaned))), 1.0)
        # Pure hum should lose most of its energy after 85 Hz high-pass filtering
        hum_only = services._clean_audio(hum, rate=16000)
        self.assertLess(float(np.sqrt(np.mean(hum_only * hum_only))), 0.15)
        # Full 16-symptom ASR prompt covers all lexicon entries
        prompt = services._asr_prompt("hi")
        for phrase in SYMPTOMS["hi"].values():
            self.assertIn(phrase, prompt)

    def test_repair_asr_llm_skips_clean_and_validates_script(self):
        # Clean symptom already matched by lexicon -> skips LLM call
        with patch.object(services, "llm_target", side_effect=AssertionError("Should not call LLM")):
            self.assertEqual(services._repair_asr_llm("मुझे बुखार है", "hi"), "मुझे बुखार है")

        # Unmatched noisy text -> uses mocked Ollama and rejects foreign script
        bad_resp = SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"message": {"content": "Hello fever"}})
        with patch.object(services, "llm_target", return_value="ollama:phc-gemma"), \
             patch("requests.post", return_value=bad_resp):
            self.assertEqual(services._repair_asr_llm("मुझे बुकर जैसा लग रहा", "hi"), "मुझे बुकर जैसा लग रहा")

        ok_resp = SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"message": {"content": "मुझे बुखार जैसा लग रहा है"}})
        with patch.object(services, "llm_target", return_value="ollama:phc-gemma"), \
             patch("requests.post", return_value=ok_resp):
            self.assertEqual(services._repair_asr_llm("मुझे बुकर जैसा लग रहा", "hi"), "मुझे बुखार जैसा लग रहा है")

    def test_notify_phone_and_manual_links(self):
        self.assertEqual(notify.normalize_phone("98765 43210"), "+919876543210")
        self.assertEqual(notify.normalize_phone("+91-9876543210"), "+919876543210")
        self.assertEqual(notify.normalize_phone("09876543210"), "+919876543210")
        self.assertIsNone(notify.normalize_phone("12345"))

        User = get_user_model()
        doc = User.objects.create_user(username="doc@phc.in", email="doc@phc.in", password="Password123!", first_name="Asha")
        p = Patient.objects.create(name="Ramesh", age=40, sex="M", language="hi", phone="+919876543210", consent_messages=True, created_by=doc)
        c = Consultation.objects.create(patient=p, doctor=doc)
        rx = Prescription.objects.create(consultation=c, advice_local="आराम करें")
        rx.items.create(medicine="Paracetamol", dose="500 mg", frequency="BD", timing="after_food", duration_value=3, duration_unit="days")

        with patch.dict("os.environ", {"FAST2SMS_API_KEY": "", "TWILIO_SID": "", "TWILIO_TOKEN": "", "TWILIO_FROM": "", "TWILIO_MESSAGING_SERVICE_SID": ""}):
            sms = notify.send(rx, "sms", p.phone)
        self.assertTrue(sms["url"].startswith("sms:+919876543210?body="))

        # Fast2SMS success (takes priority over Twilio)
        f2s_calls = []

        def fake_f2s(url, timeout=30, headers=None, json=None):
            f2s_calls.append((url, headers, json))
            return SimpleNamespace(ok=True, status_code=200, json=lambda: {"return": True, "message": ["SMS sent successfully."]})

        with patch.dict("os.environ", {"FAST2SMS_API_KEY": "test-f2s-key", "TWILIO_SID": "AC123", "TWILIO_TOKEN": "tok", "TWILIO_FROM": "+17372212163"}), \
             patch("clinic.notify.requests.post", side_effect=fake_f2s):
            ok_sms = notify.send(rx, "sms", p.phone)
        self.assertEqual(ok_sms["status"], "sent")
        self.assertIn("Fast2SMS", ok_sms["detail"])
        self.assertEqual(f2s_calls[0][2]["numbers"], "9876543210")
        self.assertEqual(f2s_calls[0][2]["language"], "unicode")

        fake_resp = SimpleNamespace(
            ok=False,
            status_code=400,
            text="",
            json=lambda: {"code": 21606, "message": "The From phone number +919324867363 is not a valid, SMS-capable inbound phone number."},
        )
        with patch.dict("os.environ", {"FAST2SMS_API_KEY": "", "TWILIO_SID": "AC123", "TWILIO_TOKEN": "tok", "TWILIO_FROM": "+919324867363"}), \
             patch("clinic.notify.requests.post", return_value=fake_resp):
            err = notify.send(rx, "sms", p.phone)
        self.assertEqual(err["status"], "failed")
        self.assertIn("21606", err["detail"])
        self.assertIn("not a valid", err["detail"])

    def test_translate_script_guard_rejects_garbled_ollama_and_falls_back(self):
        self.assertFalse(services._is_valid_translation("Take one tablet twice a day", "en", "kn"))
        self.assertFalse(services._is_valid_translation("ອາຫານ ಸೇವಿಸಿ ನಂತರ ದಿನละ două", "en", "kn"))
        self.assertTrue(services._is_valid_translation("Paracetamol 500 mg ದಿನಕ್ಕೆ ಎರಡು ಬಾರಿ ತೆಗೆದುಕೊಳ್ಳಿ.", "en", "kn"))
        self.assertFalse(services._is_valid_translation("मला ताप आहे", "mr", "en"))

        with patch.dict("os.environ", {"MT_ENGINE": "ollama,nllb"}), \
             patch.dict(services.MT_ENGINES, {
                 "ollama": lambda text, src, tgt: "ອາຫານ ಸೇವಿಸಿ două",
                 "nllb": lambda text, src, tgt: "ದಿನಕ್ಕೆ ಎರಡು ಬಾರಿ ತೆಗೆದುಕೊಳ್ಳಿ.",
             }):
            out = services.translate("Take twice a day", "en", "kn")
        self.assertEqual(out, "ದಿನಕ್ಕೆ ಎರಡು ಬಾರಿ ತೆಗೆದುಕೊಳ್ಳಿ.")
        with patch.dict("os.environ", {"MT_ENGINE": "indictrans2,ollama,nllb", "MT_ENGINE_INDIC_EN": "", "MT_ENGINE_EN_INDIC": ""}):
            self.assertEqual(services._engine_order("mr", "en"), ["indictrans2", "nllb", "ollama"])
            self.assertEqual(services._engine_order("en", "mr"), ["indictrans2", "ollama", "nllb"])

    def test_ollama_mt_model_prefers_phc_gemma_and_skips_missing_indictrans2(self):
        services._ollama_mt_model.cache_clear()
        services._MT_BAD.discard("indictrans2")
        fake_tags = SimpleNamespace(json=lambda: {"models": [{"name": "gemma3:latest"}, {"name": "phc-gemma:latest"}]})
        with patch.dict("os.environ", {"MT_OLLAMA_MODEL": ""}, clear=False), \
             patch("requests.get", return_value=fake_tags):
            self.assertEqual(services._ollama_mt_model(), "phc-gemma:latest")
        services._ollama_mt_model.cache_clear()

        with patch.dict("os.environ", {"MT_ENGINE_INDIC_EN": "indictrans2,ollama"}), \
             patch("importlib.util.find_spec", side_effect=lambda n: None if n == "IndicTransToolkit" else object()), \
             patch.dict(services.MT_ENGINES, {"ollama": lambda t, s, g: "I have fever"}):
            self.assertEqual(services.translate("मला ताप आहे", "mr", "en"), "I have fever")
            self.assertIn("indictrans2", services._MT_BAD)
        services._MT_BAD.discard("indictrans2")


class ClinicViewTests(TestCase):
    def setUp(self):
        cache.clear()
        User = get_user_model()
        self.doc1 = User.objects.create_user(username="d1@phc.in", email="d1@phc.in", password="StrongPass123!", first_name="Doc", last_name="One")
        self.doc2 = User.objects.create_user(username="d2@phc.in", email="d2@phc.in", password="StrongPass123!", first_name="Doc", last_name="Two")
        self.patient = Patient.objects.create(
            name="Sita", age=32, sex="F", phone="+919876543210", consent_messages=True, language="hi", created_by=self.doc1
        )
        self.consult = Consultation.objects.create(patient=self.patient, doctor=self.doc1)

    def test_login_and_lockout_after_five_failures(self):
        for _ in range(5):
            r = self.client.post(reverse("login"), {"email": "d1@phc.in", "password": "wrong"})
            self.assertEqual(r.status_code, 200)
            self.assertContains(r, "Incorrect email or password.")
        r = self.client.post(reverse("login"), {"email": "d1@phc.in", "password": "StrongPass123!"})
        self.assertContains(r, "Too many attempts.")

    def test_doctor_ownership_isolation(self):
        self.client.force_login(self.doc2)
        self.assertEqual(self.client.get(reverse("patient_detail", args=[self.patient.pk])).status_code, 404)
        self.assertEqual(self.client.get(reverse("consultation", args=[self.consult.pk])).status_code, 404)
        self.assertEqual(self.client.post(reverse("api_message", args=[self.consult.pk]), {"sender": "patient", "text": "test"}).status_code, 404)

    def test_start_visit_creates_patient_and_consultation(self):
        self.client.force_login(self.doc1)
        r = self.client.post(reverse("start"), {
            "name": "Mohan",
            "age": "65",
            "sex": "M",
            "phone": "9811122233",
            "language": "mr",
            "consent": "on",
        })
        self.assertEqual(r.status_code, 302)
        p = Patient.objects.get(name="Mohan")
        self.assertEqual(p.phone, "+919811122233")
        self.assertTrue(p.consent_messages)
        self.assertEqual(p.created_by, self.doc1)

    @override_settings(MEDIA_ROOT=tempfile.gettempdir())
    def test_api_message_patient_wav_and_doctor_reply_and_feed(self):
        self.client.force_login(self.doc1)
        wav = SimpleUploadedFile("speech.wav", _make_wav_bytes(np.zeros(1600, dtype=np.float32)), content_type="audio/wav")
        with patch.object(services, "transcribe", return_value="मुझे सीने में दर्द है"), \
             patch.object(services, "translate", return_value="I have chest pain"), \
             patch.object(services, "extract", return_value={"age_years": 32, "complaints": [{"symptom": "chest pain", "duration_days": 1}]}):
            r = self.client.post(reverse("api_message", args=[self.consult.pk]), {"sender": "patient", "audio": wav})
        self.assertEqual(r.status_code, 200)
        self.consult.refresh_from_db()
        self.assertEqual(self.consult.triage_level, "RED")
        self.assertIn("chest pain", self.consult.summary_en)

        with patch.object(services, "translate", return_value="कृपया अभी बैठ जाएं"):
            r2 = self.client.post(reverse("api_message", args=[self.consult.pk]), {"sender": "doctor", "text": "Please sit down now"})
        self.assertEqual(r2.status_code, 200)
        r2_data = json.loads(r2.content)
        self.assertEqual(r2_data["translated_text"], "कृपया अभी बैठ जाएं")
        self.assertEqual(r2_data["target_lang"], "hi")
        self.assertIn("/voice/", r2_data["voice_url"])
        self.assertIn("msg-speak-btn", r2_data["message"])

        feed = self.client.get(reverse("patient_feed", args=[self.consult.pk]))
        self.assertEqual(feed.status_code, 200)
        data = json.loads(feed.content)
        self.assertEqual(len(data["messages"]), 1)
        self.assertEqual(data["messages"][0]["text"], "कृपया अभी बैठ जाएं")

    @override_settings(MEDIA_ROOT=tempfile.gettempdir())
    def test_prescription_edit_print_and_send(self):
        self.client.force_login(self.doc1)
        self.assertEqual(self.client.get(reverse("rx_edit", args=[self.consult.pk])).status_code, 200)
        with patch.object(services, "translate", return_value="खूब पानी पिएं"), \
             patch("clinic.pdf.build_pdf", return_value=None):
            r = self.client.post(reverse("rx_edit", args=[self.consult.pk]), {
                "diagnosis": "Viral fever",
                "medicine": ["Paracetamol"],
                "dose": ["500 mg"],
                "frequency": ["BD"],
                "timing": ["after_food"],
                "dur_value": ["3"],
                "dur_unit": ["days"],
                "advice_en": "Drink plenty of water",
                "advice_local": "",
                "follow_up_on": "2026-12-10",
            })
        self.assertEqual(r.status_code, 302)
        rx = Prescription.objects.get(consultation=self.consult)
        self.assertEqual(rx.advice_local, "खूब पानी पिएं")

        self.assertEqual(self.client.get(reverse("rx_detail", args=[rx.pk])).status_code, 200)
        # Missing PDF on disk should trigger regeneration instead of raising FileNotFoundError
        rx.pdf.name = "prescriptions/missing_rx.pdf"
        rx.save(update_fields=["pdf"])

        def _fake_build(target_rx):
            from django.core.files.base import ContentFile
            target_rx.pdf.save(f"rx_{target_rx.pk}.pdf", ContentFile(b"%PDF-1.4\n%ok"), save=True)

        with patch("clinic.pdf.build_pdf", side_effect=_fake_build):
            pdf_resp = self.client.get(reverse("rx_pdf", args=[rx.pk]))
        self.assertEqual(pdf_resp.status_code, 200)
        self.assertEqual(pdf_resp["Content-Type"], "application/pdf")
        pdf_resp.close()
        rx.refresh_from_db()
        rx.pdf.delete(save=False)
        pr = self.client.get(reverse("rx_print", args=[rx.pk]))
        self.assertEqual(pr.status_code, 200)
        self.assertContains(pr, "/static/fonts/NotoSans-Regular.ttf")
        self.assertNotContains(pr, "/static/clinic/fonts/")

        self.assertEqual(self.client.post(reverse("rx_send", args=[rx.pk, "whatsapp"])).status_code, 404)

        with patch.dict("os.environ", {"FAST2SMS_API_KEY": "", "TWILIO_SID": "", "TWILIO_TOKEN": "", "TWILIO_FROM": "", "TWILIO_MESSAGING_SERVICE_SID": ""}):
            send_resp = self.client.post(reverse("rx_send", args=[rx.pk, "sms"]))
        self.assertEqual(send_resp.status_code, 302)
        self.assertTrue(send_resp["Location"].startswith("sms:+919876543210?body="))
        self.assertEqual(Delivery.objects.filter(prescription=rx, channel="sms", status="opened").count(), 1)

        # Consent revoked blocks sending
        self.patient.consent_messages = False
        self.patient.save(update_fields=["consent_messages"])
        blocked = self.client.post(reverse("rx_send", args=[rx.pk, "sms"]))
        self.assertRedirects(blocked, reverse("rx_detail", args=[rx.pk]))
        self.assertEqual(Delivery.objects.filter(prescription=rx, channel="sms").count(), 1)

    def test_system_page_and_extraction_test_endpoint(self):
        self.client.force_login(self.doc1)
        r = self.client.get(reverse("system"))
        self.assertEqual(r.status_code, 200)
        checks = {c["name"]: c for c in health.run_checks()}
        self.assertTrue(checks["Speech to text - Whisper model"]["ok"])

        with patch.object(services, "llm_target", return_value=None):
            t = self.client.post(reverse("system_test", args=["extraction"]))
        self.assertEqual(t.status_code, 200)
        self.assertTrue(json.loads(t.content)["ok"])

    @override_settings(MEDIA_ROOT=tempfile.gettempdir())
    def test_doctor_profile_and_certificate(self):
        self.client.force_login(self.doc1)
        self.assertEqual(self.client.get(reverse("profile")).status_code, 200)
        photo = SimpleUploadedFile("doc.png", b"\x89PNG\r\n\x1a\nfake", content_type="image/png")
        cert = SimpleUploadedFile("cert.pdf", b"%PDF-1.4\n%fake", content_type="application/pdf")
        r = self.client.post(reverse("profile"), {
            "full_name": "Swati Rao",
            "qualification": "MBBS, MD",
            "registration_no": "MMC-2021-48291",
            "specialization": "Community Medicine",
            "clinic_name": "PHC Pune",
            "phone": "+919876543210",
            "certificate_title": "Medical Registration Certificate",
            "certificate_issued_by": "Maharashtra Medical Council",
            "certificate_year": "2021",
            "photo": photo,
            "certificate": cert,
        })
        self.assertRedirects(r, reverse("profile"))
        prof = DoctorProfile.objects.get(user=self.doc1)
        self.assertEqual(prof.qualification, "MBBS, MD")
        self.assertEqual(prof.registration_no, "MMC-2021-48291")
        r_photo = self.client.get(reverse("doctor_file", args=["photo"]))
        self.assertEqual(r_photo.status_code, 200)
        r_photo.close()
        r_cert = self.client.get(reverse("doctor_file", args=["certificate"]))
        self.assertEqual(r_cert.status_code, 200)
        r_cert.close()
        prof.photo.delete(save=False)
        prof.certificate.delete(save=False)

    def test_edit_patient_message_retranslates_and_updates_triage(self):
        self.client.force_login(self.doc1)
        m = Message.objects.create(
            consultation=self.consult, sender="patient", source_lang="mr", target_lang="en",
            source_text="माला ताप", translated_text="garbled",
        )
        with patch.object(services, "translate", return_value="I have chest pain"), \
             patch.object(services, "extract", return_value={"age_years": 32, "complaints": [{"symptom": "chest pain", "duration_days": 1}]}):
            r = self.client.post(reverse("api_edit_message", args=[self.consult.pk, m.pk]), {
                "text": "मला छातीत दुखत आहे",
            })
        self.assertEqual(r.status_code, 200)
        m.refresh_from_db()
        self.consult.refresh_from_db()
        self.assertEqual(m.translated_text, "I have chest pain")
        self.assertEqual(self.consult.triage_level, "RED")

        self.client.force_login(self.doc2)
        self.assertEqual(self.client.post(reverse("api_edit_message", args=[self.consult.pk, m.pk]), {"text": "hack"}).status_code, 404)

    def test_doctor_onboarding_profile_then_default_password_change_and_email_code_reset(self):
        import re
        from django.core import mail
        from django.core.management import call_command

        # Login page links to forgot password
        login_page = self.client.get(reverse("login"))
        self.assertContains(login_page, "SamvadCare")
        self.assertContains(login_page, reverse("forgot_password"))

        # Admin creates initial doctor with a common/default password -> sends credentials email & sets flag
        mail.outbox.clear()
        call_command("create_doctor", "newdoc@phc.in", name="New Doctor", password="CommonInitPass123!")
        new_doc = get_user_model().objects.get(username="newdoc@phc.in")
        prof = DoctorProfile.objects.get(user=new_doc)
        self.assertTrue(prof.must_change_password)
        self.assertEqual(len(mail.outbox), 1)
        self.assertEqual(mail.outbox[0].to, ["newdoc@phc.in"])
        self.assertIn("newdoc@phc.in", mail.outbox[0].body)
        self.assertIn("CommonInitPass123!", mail.outbox[0].body)

        # Signing in with the common password redirects to Profile
        r_login = self.client.post(reverse("login"), {"email": "newdoc@phc.in", "password": "CommonInitPass123!"})
        self.assertRedirects(r_login, reverse("profile"))

        # Middleware blocks dashboard/patients until default password is changed
        self.assertRedirects(self.client.get(reverse("dashboard")), reverse("profile"))
        self.assertRedirects(self.client.get(reverse("patients")), reverse("profile"))

        # Filling and saving Profile keeps doctor on Profile while default password is unchanged
        r_prof = self.client.post(reverse("profile"), {
            "full_name": "New Doctor",
            "qualification": "MBBS",
            "registration_no": "REG-101",
        })
        self.assertRedirects(r_prof, reverse("profile"))
        prof.refresh_from_db()
        self.assertEqual(prof.qualification, "MBBS")
        self.assertTrue(prof.must_change_password)

        # Changing the default password unlocks dashboard access
        r_ok = self.client.post(reverse("change_password"), {
            "current_password": "CommonInitPass123!",
            "new_password": "PrivateDoctorPass456!",
            "confirm_password": "PrivateDoctorPass456!",
        })
        self.assertRedirects(r_ok, reverse("dashboard"))
        prof.refresh_from_db()
        self.assertFalse(prof.must_change_password)
        self.assertEqual(self.client.get(reverse("dashboard")).status_code, 200)

        # Forgot password: step 1 sends 6-digit email verification code
        self.client.post(reverse("logout"))
        mail.outbox.clear()
        r_send = self.client.post(reverse("forgot_password"), {"step": "send", "email": "newdoc@phc.in"})
        self.assertEqual(r_send.status_code, 200)
        self.assertContains(r_send, "6-digit verification code")
        self.assertEqual(len(mail.outbox), 1)
        m = re.search(r"\b(\d{6})\b", mail.outbox[0].body)
        self.assertIsNotNone(m)
        code = m.group(1)

        # Step 2: wrong code is rejected
        r_bad = self.client.post(reverse("forgot_password"), {
            "step": "verify",
            "email": "newdoc@phc.in",
            "code": "000000" if code != "000000" else "111111",
            "new_password": "AnotherDoctorPass789!",
            "confirm_password": "AnotherDoctorPass789!",
        })
        self.assertEqual(r_bad.status_code, 200)
        self.assertContains(r_bad, "Invalid verification code.")

        # Step 2: valid code updates password and allows login
        r_verify = self.client.post(reverse("forgot_password"), {
            "step": "verify",
            "email": "newdoc@phc.in",
            "code": code,
            "new_password": "AnotherDoctorPass789!",
            "confirm_password": "AnotherDoctorPass789!",
        })
        self.assertEqual(r_verify.status_code, 200)
        self.assertContains(r_verify, "Email verified and password updated")

        r_new = self.client.post(reverse("login"), {"email": "newdoc@phc.in", "password": "AnotherDoctorPass789!"})
        self.assertRedirects(r_new, reverse("dashboard"))

    @override_settings(MEDIA_ROOT=tempfile.gettempdir())
    def test_validation_and_security_hardening(self):
        self.client.force_login(self.doc1)
        # Invalid age is rejected cleanly on start visit
        bad_age = self.client.post(reverse("start"), {
            "name": "Age Test", "age": "200", "sex": "M", "language": "hi",
        })
        self.assertEqual(bad_age.status_code, 200)
        self.assertContains(bad_age, "valid age between 0 and 129")

        # Spoofed magic bytes on profile photo / certificate upload are rejected
        fake_png = SimpleUploadedFile("spoof.png", b"not-a-real-png", content_type="image/png")
        bad_photo = self.client.post(reverse("profile"), {"full_name": "Doc One", "photo": fake_png}, follow=True)
        self.assertContains(bad_photo, "valid JPG, PNG, or WEBP image")

        fake_pdf = SimpleUploadedFile("spoof.pdf", b"<html>not-pdf</html>", content_type="application/pdf")
        bad_cert = self.client.post(reverse("profile"), {"full_name": "Doc One", "certificate": fake_pdf}, follow=True)
        self.assertContains(bad_cert, "valid PDF, JPG, PNG, or WEBP file")

        # Oversized audio upload (> 15 MB) is rejected before saving
        big_audio = SimpleUploadedFile("big.wav", b"0" * (15 * 1024 * 1024 + 1), content_type="audio/wav")
        r_big = self.client.post(reverse("api_message", args=[self.consult.pk]), {"sender": "patient", "audio": big_audio})
        self.assertEqual(r_big.status_code, 413)

        # Expired password reset code is rejected even if cache entry still exists
        self.client.post(reverse("logout"))
        cache.set("reset_code:d1@phc.in", {"hash": "abc", "tries": 0, "exp": 1.0}, 600)
        r_exp = self.client.post(reverse("forgot_password"), {
            "step": "verify", "email": "d1@phc.in", "code": "123456",
            "new_password": "AnotherDoctorPass789!", "confirm_password": "AnotherDoctorPass789!",
        })
        self.assertContains(r_exp, "expired or too many wrong attempts")

    @override_settings(MEDIA_ROOT=tempfile.gettempdir())
    def test_api_transcribe_preview_and_consultation_voice_review_ui(self):
        self.client.force_login(self.doc1)
        page = self.client.get(reverse("consultation", args=[self.consult.pk]))
        self.assertEqual(page.status_code, 200)
        self.assertContains(page, 'id="review-speech"')
        self.assertContains(page, 'id="voice-review-bar"')
        self.assertContains(page, 'id="play-rec"')
        self.assertContains(page, 'id="speak-preview"')
        self.assertContains(page, f"Send · {SEND_LABEL['hi']}")
        self.assertContains(page, 'id="patient-prompts"')
        self.assertContains(page, SYMPTOMS["hi"]["fever"])

        for lang in list(LANGS) + ["en"]:
            self.assertTrue(SEND_LABEL.get(lang))

        with patch.object(services, "synthesize", return_value=b"ID3fake"):
            vp = self.client.post(reverse("api_voice_preview", args=[self.consult.pk]), {"sender": "patient", "text": "मुझे बुखार है"})
        self.assertEqual(vp.status_code, 200)
        self.assertEqual(vp["Content-Type"], "audio/mpeg")
        self.assertEqual(vp.content, b"ID3fake")

        wav = SimpleUploadedFile("preview.wav", _make_wav_bytes(np.zeros(1600, dtype=np.float32)), content_type="audio/wav")
        before_count = Message.objects.filter(consultation=self.consult).count()
        with patch.object(services, "transcribe", return_value="मुझे बुखार है"):
            r = self.client.post(reverse("api_transcribe", args=[self.consult.pk]), {"sender": "patient", "audio": wav})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(json.loads(r.content)["text"], "मुझे बुखार है")
        # Preview endpoint must not save a Message row
        self.assertEqual(Message.objects.filter(consultation=self.consult).count(), before_count)

        # Ownership isolation
        self.client.force_login(self.doc2)
        wav2 = SimpleUploadedFile("preview2.wav", _make_wav_bytes(np.zeros(1600, dtype=np.float32)), content_type="audio/wav")
        self.assertEqual(
            self.client.post(reverse("api_transcribe", args=[self.consult.pk]), {"sender": "patient", "audio": wav2}).status_code,
            404,
        )


class AsyncExtractTests(TransactionTestCase):
    def test_api_message_async_extract_and_sidebar_endpoint(self):
        User = get_user_model()
        doc = User.objects.create_user(username="async@phc.in", email="async@phc.in", password="StrongPass123!")
        p = Patient.objects.create(name="Asha", age=32, sex="F", language="hi", created_by=doc)
        c = Consultation.objects.create(patient=p, doctor=doc)
        self.client.force_login(doc)
        with patch.object(services, "translate", return_value="I have fever"), \
             patch.object(services, "extract", return_value={"age_years": 32, "complaints": [{"symptom": "fever", "duration_days": 2}]}):
            r = self.client.post(reverse("api_message", args=[c.pk]), {
                "sender": "patient",
                "text": "मुझे 2 दिन से बुखार है",
                "async_extract": "1",
            })
            self.assertEqual(r.status_code, 200)
            payload = json.loads(r.content)
            self.assertTrue(payload["extracting"])
            mid = payload["mid"]
            import time
            sb_data = {"done": False}
            for _ in range(40):
                sb = self.client.get(reverse("api_sidebar", args=[c.pk]), {"mid": mid})
                sb_data = json.loads(sb.content)
                if sb_data["done"]:
                    break
                time.sleep(0.05)
        self.assertTrue(sb_data["done"])
        self.assertIn("fever", sb_data["sidebar"])
