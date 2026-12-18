"""Shared clinical lexicon for 6 Indian languages (north, east, west, south).

Used by: synthetic dataset generator, rule-based baseline, evaluation, Django app.
!! Phrases were written for prototyping. Have a native speaker / clinician per
!! language review and extend them (dialects, colloquial forms) before the demo.
"""
import difflib
import json
import re
import unicodedata

LANGS = {"hi": "Hindi", "bn": "Bengali", "mr": "Marathi",
         "ta": "Tamil", "te": "Telugu", "kn": "Kannada"}
IT2_CODE = {"hi": "hin_Deva", "bn": "ben_Beng", "mr": "mar_Deva",
            "ta": "tam_Taml", "te": "tel_Telu", "kn": "kan_Knda", "en": "eng_Latn"}
WHISPER_NAME = {"hi": "hindi", "bn": "bengali", "mr": "marathi",
                "ta": "tamil", "te": "telugu", "kn": "kannada"}

SEVERITY = {"chest pain": 2, "breathlessness": 2, "seizure": 2, "bleeding": 2,
            "dizziness": 1}  # everything else 0

SYMPTOMS = {
    "hi": {"fever": "बुखार है", "cough": "खांसी है", "headache": "सिर में दर्द है",
           "abdominal pain": "पेट में दर्द है", "vomiting": "उल्टी हो रही है",
           "diarrhoea": "दस्त हो रहे हैं", "chest pain": "सीने में दर्द है",
           "breathlessness": "सांस लेने में तकलीफ है", "body ache": "बदन में दर्द है",
           "weakness": "कमजोरी महसूस हो रही है", "dizziness": "चक्कर आ रहे हैं",
           "sore throat": "गले में दर्द है", "burning urination": "पेशाब में जलन हो रही है",
           "rash": "शरीर पर दाने निकल आए हैं", "seizure": "दौरे पड़ रहे हैं",
           "bleeding": "खून बह रहा है"},
    "bn": {"fever": "জ্বর আছে", "cough": "কাশি হচ্ছে", "headache": "মাথা ব্যথা করছে",
           "abdominal pain": "পেটে ব্যথা করছে", "vomiting": "বমি হচ্ছে",
           "diarrhoea": "পাতলা পায়খানা হচ্ছে", "chest pain": "বুকে ব্যথা করছে",
           "breathlessness": "শ্বাসকষ্ট হচ্ছে", "body ache": "গায়ে ব্যথা করছে",
           "weakness": "দুর্বল লাগছে", "dizziness": "মাথা ঘুরছে",
           "sore throat": "গলা ব্যথা করছে", "burning urination": "প্রস্রাবে জ্বালা করছে",
           "rash": "গায়ে ফুসকুড়ি হয়েছে", "seizure": "খিঁচুনি হচ্ছে",
           "bleeding": "রক্তপাত হচ্ছে"},
    "mr": {"fever": "ताप आहे", "cough": "खोकला आहे", "headache": "डोके दुखत आहे",
           "abdominal pain": "पोट दुखत आहे", "vomiting": "उलट्या होत आहेत",
           "diarrhoea": "जुलाब होत आहेत", "chest pain": "छातीत दुखत आहे",
           "breathlessness": "धाप लागत आहे", "body ache": "अंग दुखत आहे",
           "weakness": "अशक्तपणा जाणवत आहे", "dizziness": "चक्कर येत आहे",
           "sore throat": "घसा दुखत आहे", "burning urination": "लघवीला जळजळ होत आहे",
           "rash": "अंगावर पुरळ आले आहे", "seizure": "फिट येत आहे",
           "bleeding": "रक्तस्त्राव होत आहे"},
    "ta": {"fever": "காய்ச்சல் இருக்கிறது", "cough": "இருமல் இருக்கிறது",
           "headache": "தலைவலி இருக்கிறது", "abdominal pain": "வயிற்று வலி இருக்கிறது",
           "vomiting": "வாந்தி வருகிறது", "diarrhoea": "வயிற்றுப்போக்கு இருக்கிறது",
           "chest pain": "நெஞ்சு வலி இருக்கிறது", "breathlessness": "மூச்சுத் திணறல் இருக்கிறது",
           "body ache": "உடல் வலி இருக்கிறது", "weakness": "சோர்வாக இருக்கிறது",
           "dizziness": "தலை சுற்றுகிறது", "sore throat": "தொண்டை வலி இருக்கிறது",
           "burning urination": "சிறுநீர் கழிக்கும்போது எரிச்சல் இருக்கிறது",
           "rash": "உடலில் தடிப்பு இருக்கிறது", "seizure": "வலிப்பு வருகிறது",
           "bleeding": "இரத்தப்போக்கு இருக்கிறது"},
    "te": {"fever": "జ్వరం ఉంది", "cough": "దగ్గు ఉంది", "headache": "తలనొప్పి ఉంది",
           "abdominal pain": "కడుపు నొప్పి ఉంది", "vomiting": "వాంతులు అవుతున్నాయి",
           "diarrhoea": "విరేచనాలు అవుతున్నాయి", "chest pain": "ఛాతీలో నొప్పి ఉంది",
           "breathlessness": "ఊపిరి ఆడటం లేదు", "body ache": "ఒళ్ళు నొప్పులు ఉన్నాయి",
           "weakness": "నీరసంగా ఉంది", "dizziness": "తల తిరుగుతోంది",
           "sore throat": "గొంతు నొప్పి ఉంది", "burning urination": "మూత్రంలో మంట ఉంది",
           "rash": "ఒంటిపై దద్దుర్లు ఉన్నాయి", "seizure": "ఫిట్స్ వస్తున్నాయి",
           "bleeding": "రక్తస్రావం అవుతోంది"},
    "kn": {"fever": "ಜ್ವರ ಇದೆ", "cough": "ಕೆಮ್ಮು ಇದೆ", "headache": "ತಲೆನೋವು ಇದೆ",
           "abdominal pain": "ಹೊಟ್ಟೆ ನೋವು ಇದೆ", "vomiting": "ವಾಂತಿ ಆಗುತ್ತಿದೆ",
           "diarrhoea": "ಭೇದಿ ಆಗುತ್ತಿದೆ", "chest pain": "ಎದೆ ನೋವು ಇದೆ",
           "breathlessness": "ಉಸಿರಾಟದ ತೊಂದರೆ ಇದೆ", "body ache": "ಮೈ ಕೈ ನೋವು ಇದೆ",
           "weakness": "ಆಯಾಸವಾಗುತ್ತಿದೆ", "dizziness": "ತಲೆ ತಿರುಗುತ್ತಿದೆ",
           "sore throat": "ಗಂಟಲು ನೋವು ಇದೆ", "burning urination": "ಮೂತ್ರ ವಿಸರ್ಜನೆಯಲ್ಲಿ ಉರಿ ಇದೆ",
           "rash": "ಮೈಮೇಲೆ ದದ್ದು ಇದೆ", "seizure": "ಫಿಟ್ಸ್ ಬರುತ್ತಿದೆ",
           "bleeding": "ರಕ್ತಸ್ರಾವ ಆಗುತ್ತಿದೆ"},
}
SYMPTOM_LIST = sorted(SYMPTOMS["hi"])

SUBJ = {"hi": "मुझे", "bn": "আমার", "mr": "मला", "ta": "எனக்கு", "te": "నాకు", "kn": "ನನಗೆ"}
# (singular, plural) duration phrases
DUR = {"hi": ("{n} दिन से", "{n} दिन से"), "bn": ("{n} দিন ধরে", "{n} দিন ধরে"),
       "mr": ("{n} दिवसापासून", "{n} दिवसांपासून"), "ta": ("{n} நாளாக", "{n} நாட்களாக"),
       "te": ("{n} రోజుగా", "{n} రోజులుగా"), "kn": ("{n} ದಿನದಿಂದ", "{n} ದಿನಗಳಿಂದ")}
AGE = {"hi": "मेरी उम्र {n} साल है", "bn": "আমার বয়স {n} বছর", "mr": "माझे वय {n} वर्षे आहे",
       "ta": "என் வயது {n}", "te": "నా వయసు {n} సంవత్సరాలు", "kn": "ನನ್ನ ವಯಸ್ಸು {n} ವರ್ಷ"}
AGE_WORD = {"hi": "उम्र", "bn": "বয়স", "mr": "वय", "ta": "வயது", "te": "వయసు", "kn": "ವಯಸ್ಸು"}
STOP = {"hi": "।", "bn": "।", "mr": ".", "ta": ".", "te": ".", "kn": "."}


def normalize_digits(text: str) -> str:
    """Map digits of any Indic script to ASCII (ASR output may use ৩ / ३ / ౩ ...)."""
    return "".join(str(unicodedata.digit(c)) if c.isdigit() else c for c in text)


def clean_asr_text(text: str, lang: str) -> str:
    """Repair common phonetic ASR typos against SYMPTOMS[lang] and strip Whisper repeat noise."""
    text = normalize_digits((text or "").strip())
    if not text:
        return ""
    # Collapse 3+ consecutive identical words (Whisper loop artifact on noise)
    text = re.sub(r"(\S+)(?:\s+\1){2,}", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    syms = SYMPTOMS.get(lang)
    if not syms:
        return text

    phrases = sorted(syms.values(), key=len, reverse=True)
    clauses = re.split(r"([।.!?,;\n]+)", text)
    repaired = []
    for part in clauses:
        if not part or re.fullmatch(r"[।.!?,;\n]+", part):
            repaired.append(part)
            continue
        words = part.strip().split()
        if not words:
            continue
        i = 0
        out_words = []
        while i < len(words):
            matched_phrase = None
            matched_len = 0
            for phrase in phrases:
                pw = phrase.split()
                k = len(pw)
                if i + k > len(words) or len(phrase) < 5:
                    continue
                cand = " ".join(words[i : i + k])
                if cand == phrase:
                    matched_phrase, matched_len = phrase, k
                    break
                if 0.72 * len(phrase) <= len(cand) <= 1.3 * len(phrase):
                    if difflib.SequenceMatcher(None, cand, phrase).ratio() >= 0.80:
                        matched_phrase, matched_len = phrase, k
                        break
            if matched_phrase:
                out_words.append(matched_phrase)
                i += matched_len
            else:
                out_words.append(words[i])
                i += 1
        repaired.append((" " if repaired and not re.fullmatch(r"[।.!?,;\n]+", repaired[-1]) else "") + " ".join(out_words))
    return re.sub(r"\s+", " ", "".join(repaired)).strip()


def sentence(lang, symptom, days=None):
    parts = [SUBJ[lang]]
    if days:
        parts.append(DUR[lang][0 if days == 1 else 1].format(n=days))
    parts.append(SYMPTOMS[lang][symptom])
    return " ".join(parts) + STOP[lang]


def rule_predict(text: str, lang: str) -> dict:
    """Baseline extractor: phrase match + digits. Your fine-tuned LLM must beat this."""
    text = normalize_digits(text)
    age, found = None, {}
    for sent in re.split(r"[।.!?,\n]+", text):
        nums = [int(x) for x in re.findall(r"\d+", sent)]
        if AGE_WORD[lang] in sent:
            age = nums[0] if nums else age
            continue
        for sym, phrase in SYMPTOMS[lang].items():
            if phrase in sent:
                found[sym] = nums[0] if nums else None
    return {"age_years": age,
            "complaints": [{"symptom": s, "duration_days": d} for s, d in sorted(found.items())]}


def build_prompt(lang: str, text: str) -> str:
    return (f"Extract structured clinical data from this {LANGS[lang]} patient statement. "
            "Reply with JSON only: {\"age_years\": int|null, \"complaints\": "
            "[{\"symptom\": str, \"duration_days\": int|null}]}. "
            f"Allowed symptom names: {', '.join(SYMPTOM_LIST)}.\n\nStatement: {text}")


def parse_json_safe(s: str):
    m = re.search(r"\{.*\}", s, re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


def triage(struct: dict, age=None):
    """Deterministic safety rules (never left to the LLM)."""
    age = struct.get("age_years") if struct.get("age_years") is not None else age
    comps = struct.get("complaints", [])
    names = {c["symptom"] for c in comps}
    red = [f"Red flag: {c['symptom']}" for c in comps if SEVERITY.get(c["symptom"], 0) == 2]
    if red:
        return "RED", red, "Refer immediately to higher centre / call 108."
    why = []
    if age is not None and age < 5 and names & {"fever", "diarrhoea", "vomiting", "cough"}:
        why.append("Child under 5 with systemic symptoms")
    if age is not None and age >= 60 and names:
        why.append("Age 60+ with acute symptoms")
    if {"vomiting", "diarrhoea"} <= names:
        why.append("Vomiting + diarrhoea: dehydration risk")
    if "dizziness" in names:
        why.append("Dizziness: needs MO review")
    if any(c["symptom"] == "fever" and (c.get("duration_days") or 0) >= 3 for c in comps):
        why.append("Fever >= 3 days: test for malaria/dengue/typhoid")
    if why:
        return "YELLOW", why, "See Medical Officer today."
    return "GREEN", ["No red flags detected"], "Routine OPD."


def make_note(struct: dict, sex: str = "") -> str:
    parts = []
    for c in struct.get("complaints", []):
        d = c.get("duration_days")
        parts.append(f"{c['symptom']}" + (f" x {d} day(s)" if d else ""))
    who = f"{struct.get('age_years') or 'Unknown-age'} yr {({'M': 'male', 'F': 'female'}).get(sex, 'patient')}"
    return f"{who} presenting with " + (", ".join(parts) or "no recognised complaints") + "."
