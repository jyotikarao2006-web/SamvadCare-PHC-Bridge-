"""Fixed, reviewable phrase book for prescriptions (NOT machine translated).
Dosing words are high-stakes, so they come from this table, not from an MT model.
!! Have a native speaker + pharmacist verify each language before real use.
"""
FREQ_CHOICES = [("OD", "Once a day"), ("BD", "Twice a day"), ("TDS", "Three times a day"),
                ("HS", "At bedtime"), ("SOS", "Only if needed")]
TIMING_CHOICES = [("", "-"), ("after_food", "After food"), ("before_food", "Before food"),
                  ("empty", "On an empty stomach")]
UNIT_CHOICES = [("days", "days"), ("weeks", "weeks")]

FREQ = {
 "en": {"OD": "Once a day", "BD": "Twice a day", "TDS": "Three times a day", "HS": "At bedtime", "SOS": "Only if needed"},
 "hi": {"OD": "दिन में एक बार", "BD": "दिन में दो बार", "TDS": "दिन में तीन बार", "HS": "रात को सोते समय", "SOS": "ज़रूरत पड़ने पर ही"},
 "bn": {"OD": "দিনে একবার", "BD": "দিনে দুইবার", "TDS": "দিনে তিনবার", "HS": "রাতে ঘুমানোর আগে", "SOS": "প্রয়োজন হলে"},
 "mr": {"OD": "दिवसातून एकदा", "BD": "दिवसातून दोनदा", "TDS": "दिवसातून तीनदा", "HS": "रात्री झोपण्यापूर्वी", "SOS": "गरज असल्यासच"},
 "ta": {"OD": "ஒரு நாளைக்கு ஒரு முறை", "BD": "ஒரு நாளைக்கு இரண்டு முறை", "TDS": "ஒரு நாளைக்கு மூன்று முறை", "HS": "இரவு தூங்கும் முன்", "SOS": "தேவைப்பட்டால் மட்டும்"},
 "te": {"OD": "రోజుకు ఒకసారి", "BD": "రోజుకు రెండుసార్లు", "TDS": "రోజుకు మూడుసార్లు", "HS": "రాత్రి పడుకునే ముందు", "SOS": "అవసరమైతే మాత్రమే"},
 "kn": {"OD": "ದಿನಕ್ಕೆ ಒಂದು ಬಾರಿ", "BD": "ದಿನಕ್ಕೆ ಎರಡು ಬಾರಿ", "TDS": "ದಿನಕ್ಕೆ ಮೂರು ಬಾರಿ", "HS": "ರಾತ್ರಿ ಮಲಗುವ ಮೊದಲು", "SOS": "ಅಗತ್ಯವಿದ್ದಾಗ ಮಾತ್ರ"},
}
TIMING = {
 "en": {"after_food": "After food", "before_food": "Before food", "empty": "On an empty stomach"},
 "hi": {"after_food": "खाने के बाद", "before_food": "खाने से पहले", "empty": "खाली पेट"},
 "bn": {"after_food": "খাওয়ার পরে", "before_food": "খাওয়ার আগে", "empty": "খালি পেটে"},
 "mr": {"after_food": "जेवणानंतर", "before_food": "जेवणापूर्वी", "empty": "रिकाम्या पोटी"},
 "ta": {"after_food": "சாப்பிட்ட பிறகு", "before_food": "சாப்பிடுவதற்கு முன்", "empty": "வெறும் வயிற்றில்"},
 "te": {"after_food": "భోజనం తర్వాత", "before_food": "భోజనానికి ముందు", "empty": "ఖాళీ కడుపుతో"},
 "kn": {"after_food": "ಊಟದ ನಂತರ", "before_food": "ಊಟದ ಮೊದಲು", "empty": "ಖಾಲಿ ಹೊಟ್ಟೆಯಲ್ಲಿ"},
}
DURATION = {  # (days, weeks)
 "en": ("{n} days", "{n} weeks"), "hi": ("{n} दिन", "{n} सप्ताह"), "bn": ("{n} দিন", "{n} সপ্তাহ"),
 "mr": ("{n} दिवस", "{n} आठवडे"), "ta": ("{n} நாட்கள்", "{n} வாரங்கள்"),
 "te": ("{n} రోజులు", "{n} వారాలు"), "kn": ("{n} ದಿನಗಳು", "{n} ವಾರಗಳು")}
LABELS = {  # medicine, how to take, advice, follow-up
 "en": ("Medicine", "How to take", "Advice", "Follow-up"),
 "hi": ("दवा", "कैसे लें", "सलाह", "अगली जाँच"),
 "bn": ("ওষুধ", "কীভাবে খাবেন", "পরামর্শ", "পরবর্তী পরীক্ষা"),
 "mr": ("औषध", "कसे घ्यावे", "सल्ला", "पुढील तपासणी"),
 "ta": ("மருந்து", "எப்படி எடுத்துக்கொள்வது", "ஆலோசனை", "அடுத்த பரிசோதனை"),
 "te": ("మందు", "ఎలా వాడాలి", "సలహా", "తదుపరి పరీక్ష"),
 "kn": ("ಔಷಧ", "ಹೇಗೆ ತೆಗೆದುಕೊಳ್ಳಬೇಕು", "ಸಲಹೆ", "ಮುಂದಿನ ತಪಾಸಣೆ")}
HEADER = {  # "Prescription from Dr {doctor}:"
 "hi": "डॉ. {doctor} की पर्ची:", "bn": "ডা. {doctor}-এর প্রেসক্রিপশন:",
 "mr": "डॉ. {doctor} यांचे प्रिस्क्रिप्शन:", "ta": "டாக்டர் {doctor} வழங்கிய மருந்துச் சீட்டு:",
 "te": "డాక్టర్ {doctor} ఇచ్చిన ప్రిస్క్రిప్షన్:", "kn": "ಡಾ. {doctor} ಅವರ ಪ್ರಿಸ್ಕ್ರಿಪ್ಷನ್:",
 "en": "Prescription from Dr {doctor}:"}
SEND_LABEL = {
 "en": "Send", "hi": "भेजें", "bn": "পাঠান",
 "mr": "पाठवा", "ta": "அனுப்பு", "te": "పంపండి", "kn": "ಕಳುಹಿಸಿ"}


def how_to_take(freq, timing, value, unit, lang):
    parts = [FREQ[lang].get(freq, "")]
    if timing:
        parts.append(TIMING[lang].get(timing, ""))
    if value:
        parts.append(DURATION[lang][1 if unit == "weeks" else 0].format(n=value))
    return " · ".join(p for p in parts if p)


def summary_text(items, lang, doctor, follow_up=None, advice_local=""):
    """Short message for SMS in the patient's language."""
    lines = [HEADER[lang].format(doctor=doctor)]
    for it in items:
        name = f"{it['medicine']} {it['dose']}".strip()
        lines.append(f"- {name}: {how_to_take(it['frequency'], it['timing'], it['duration_value'], it['duration_unit'], lang)}")
    if advice_local:
        lines.append(f"{LABELS[lang][2]}: {advice_local}")
    if follow_up:
        lines.append(f"{LABELS[lang][3]}: {follow_up:%d-%m-%Y}")
    return "\n".join(lines)
