import streamlit as st
import pandas as pd
import json
import re
import os
import matplotlib.pyplot as plt
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv

# ─────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="AI Soil Advisor",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# Load CSS
# ─────────────────────────────────────────────
with open("assets/style.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
load_dotenv(BASE_DIR / ".env")

client = None


def get_api_key_status():
    """Return masked Groq API-key status without exposing the secret."""
    api_key = (
        os.getenv("GROQ_API_KEY", "")
        or os.getenv("GROK_API_KEY", "")
    ).strip().strip('"').strip("'")
    if not api_key or api_key == "groq-your-key-here":
        return False, "Missing GROQ_API_KEY in .env"
    if not api_key.startswith("gsk_"):
        return False, "GROQ_API_KEY format looks invalid; Groq keys normally start with gsk_"
    masked = f"{api_key[:7]}...{api_key[-4:]}" if len(api_key) > 12 else "***"
    return True, f"Groq key loaded: {masked}"


def get_groq_client():
    """Create the Groq client from .env only when it is needed."""
    global client
    if client is None:
        api_key = (
            os.getenv("GROQ_API_KEY", "")
            or os.getenv("GROK_API_KEY", "")
        ).strip().strip('"').strip("'")
        if not api_key or api_key == "groq-your-key-here":
            raise RuntimeError(
                "GROQ_API_KEY is missing. Add your real Groq key in the project .env file, "
                "then restart Streamlit."
            )
        client = OpenAI(
            api_key=api_key,
            base_url="https://api.groq.com/openai/v1"
        )
    return client


def response_text(response):
    """Return text from Groq response."""
    return response.choices[0].message.content or ""


def extract_json_object(text):
    """Extract the first top-level JSON object from a model response."""
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return text
    return text[start:end + 1]


def escape_control_chars_in_json_strings(text):
    """Escape raw newlines/tabs inside JSON strings while preserving JSON whitespace."""
    result = []
    in_string = False
    escaped = False

    for char in text:
        if escaped:
            result.append(char)
            escaped = False
            continue

        if char == "\\":
            result.append(char)
            escaped = True
            continue

        if char == '"':
            result.append(char)
            in_string = not in_string
            continue

        if in_string and char == "\n":
            result.append("\\n")
        elif in_string and char == "\r":
            result.append("\\r")
        elif in_string and char == "\t":
            result.append("\\t")
        elif in_string and ord(char) < 32:
            result.append(" ")
        else:
            result.append(char)

    return "".join(result)


def parse_report_json(raw):
    """Parse model JSON with cleanup for common LLM formatting mistakes."""
    cleaned = re.sub(r"```(?:json)?|```", "", raw).strip()
    cleaned = extract_json_object(cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        cleaned = escape_control_chars_in_json_strings(cleaned)
        return json.loads(cleaned)


def as_list(value):
    """Normalize report fields that should be lists."""
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [str(value)]


def as_number_or_none(value):
    """Normalize model dose values before calculations and Streamlit tables."""
    if value in (None, "", "NA", "N/A", "null"):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    match = re.search(r"-?\d+(?:\.\d+)?", str(value))
    return float(match.group(0)) if match else None


def normalize_report_data(data, inputs):
    """Ensure report data has the shape expected by the UI."""
    fallback = local_report(inputs)
    if not isinstance(data, dict):
        data = {}

    report = data.get("soil_health_report")
    if not isinstance(report, dict):
        report = {}
    fallback_report = fallback["soil_health_report"]
    key_concerns = as_list(report.get("key_concerns") or fallback_report["key_concerns"])
    for concern in deterministic_nutrient_concerns(inputs):
        if concern not in key_concerns:
            key_concerns.append(concern)

    normalized_report = {
        "overall_rating": str(report.get("overall_rating") or fallback_report["overall_rating"]),
        "summary": str(report.get("summary") or fallback_report["summary"]),
        "ph_analysis": str(report.get("ph_analysis") or fallback_report["ph_analysis"]),
        "macronutrient_analysis": deterministic_macronutrient_analysis(inputs),
        "micronutrient_analysis": str(report.get("micronutrient_analysis") or fallback_report["micronutrient_analysis"]),
        "organic_matter_analysis": str(report.get("organic_matter_analysis") or fallback_report["organic_matter_analysis"]),
        "key_concerns": key_concerns,
        "management_tips": as_list(report.get("management_tips") or fallback_report["management_tips"]),
    }

    return {
        "soil_health_report": normalized_report,
        "fertiliser_recommendations": deterministic_fertiliser_recommendations(inputs),
        "crop_suitability": str(data.get("crop_suitability") or fallback["crop_suitability"]),
        "agronomic_references": as_list(data.get("agronomic_references") or fallback["agronomic_references"]),
    }


LANGUAGES = {
    "English": "English",
    "Hindi (हिन्दी)": "Hindi",
    "Tamil (தமிழ்)": "Tamil",
    "Telugu (తెలుగు)": "Telugu",
    "Kannada (ಕನ್ನಡ)": "Kannada",
    "Marathi (मराठी)": "Marathi",
    "Bengali (বাংলা)": "Bengali",
    "Gujarati (ગુજરાતી)": "Gujarati",
    "Punjabi (ਪੰਜਾਬੀ)": "Punjabi",
    "Odia (ଓଡ଼ିଆ)": "Odia",
    "Malayalam (മലയാളം)": "Malayalam",
}

UI_TEXT = {
    "English": {
        "settings": "Settings",
        "select_language": "Select Language / भाषा चुनें",
        "language_help": "All reports, tips, chatbot responses, and form labels will use this language",
        "navigation": "Navigation",
        "go_to": "Go to",
        "page_soil": "Soil Analysis",
        "page_fertiliser": "Fertiliser Calculator",
        "page_chat": "AI Chatbot",
        "page_vocab": "Vocabulary",
        "soil_title": "AI-Powered Soil Report Interpreter",
        "soil_subtitle": "Enter your soil test values to get a detailed health report and fertiliser recommendations",
        "basic_info": "Basic Farm Information",
        "crop": "Crop to be Grown *",
        "soil_type": "Soil Type",
        "state": "State / Region",
        "state_placeholder": "e.g. Maharashtra, Tamil Nadu",
        "farm_size": "Farm Size (acres)",
        "season": "Season",
        "primary_params": "Primary Soil Parameters",
        "na_caption": "Select 'NA' if the value is not available in your soil report",
        "ph_help": "Soil pH (0-14). Typical: 6.0-7.5",
        "ec_help": "Electrical Conductivity",
        "oc_help": "OC%: Low <0.5, Medium 0.5-0.75, High >0.75",
        "macronutrients": "Macronutrients (kg/ha)",
        "secondary_nutrients": "Secondary Nutrients (meq/100g)",
        "micronutrients": "Micronutrients (ppm) - Optional",
        "leave_na": "Leave as 'NA' if not tested",
        "generate_report": "Generate Soil Health Report",
        "validation_error": "Please correct these soil values before generating a report:",
        "report_title": "Soil Health Report",
        "overall_rating": "Overall Rating",
        "summary": "Summary",
        "crop_suitability": "Crop Suitability",
        "analysis": "Analysis",
        "key_concerns": "Key Concerns",
        "management_tips": "Management Tips",
        "references": "References",
        "ph_analysis": "pH Analysis",
        "organic_matter": "Organic Matter",
        "macro_analysis": "Macronutrients (N-P-K)",
        "micro_analysis": "Micronutrients",
        "fert_recs": "Fertiliser Recommendations",
        "download_report": "Download Report",
        "fert_title": "Fertiliser Product & Cost Calculator",
        "fert_subtitle": "Convert nutrient recommendations into actual fertiliser products with quantity and cost estimates",
        "need_report": "Please generate a soil health report first from the Soil Analysis page.",
        "adjust_farm": "Adjust Farm Size (acres)",
        "adjust_farm_help": "Change farm size to recalculate quantities",
        "recommended_products": "Recommended Fertiliser Products",
        "cost_breakdown": "Cost Breakdown by Product",
        "organic_options": "Organic Fertiliser Options",
        "organic_caption": "Organic quantities based on standard 2 tonnes/ha application rate",
        "chat_title": "AI Soil Advisory Chatbot",
        "chat_subtitle": "Ask any farming or soil-related question in your preferred language",
        "report_loaded": "Your soil report is loaded as context. The chatbot knows your soil data!",
        "report_missing_chat": "Generate a soil report first for personalized answers. You can still ask general farming questions.",
        "quick_questions": "Quick Questions:",
        "ask_placeholder": "e.g. My soil pH is 5.5, what should I add?",
        "send": "Send",
        "clear_chat": "Clear Chat",
        "vocab_title": "Agricultural Vocabulary",
        "vocab_subtitle": "Important technical terms explained in simple language",
        "search_term": "Search term...",
        "definition": "Definition:",
        "ideal": "Ideal:",
    },
    "Hindi": {
        "settings": "सेटिंग्स", "select_language": "भाषा चुनें", "navigation": "नेविगेशन", "go_to": "जाएँ",
        "page_soil": "मिट्टी विश्लेषण", "page_fertiliser": "उर्वरक कैलकुलेटर", "page_chat": "AI चैटबॉट", "page_vocab": "शब्दावली",
        "soil_title": "AI आधारित मिट्टी रिपोर्ट", "soil_subtitle": "मिट्टी जांच मान दर्ज करें और स्वास्थ्य रिपोर्ट व उर्वरक सलाह पाएं",
        "basic_info": "मूल खेत जानकारी", "crop": "उगाई जाने वाली फसल *", "soil_type": "मिट्टी का प्रकार", "state": "राज्य / क्षेत्र",
        "farm_size": "खेत का आकार (एकड़)", "season": "मौसम", "primary_params": "मुख्य मिट्टी पैरामीटर",
        "na_caption": "यदि मान उपलब्ध नहीं है तो 'NA' चुनें", "macronutrients": "मुख्य पोषक तत्व (kg/ha)",
        "secondary_nutrients": "द्वितीयक पोषक तत्व (meq/100g)", "micronutrients": "सूक्ष्म पोषक तत्व (ppm) - वैकल्पिक",
        "leave_na": "जांच नहीं हुई हो तो 'NA' रखें", "generate_report": "मिट्टी स्वास्थ्य रिपोर्ट बनाएं",
        "validation_error": "रिपोर्ट बनाने से पहले ये मान ठीक करें:", "report_title": "मिट्टी स्वास्थ्य रिपोर्ट",
        "overall_rating": "कुल रेटिंग", "summary": "सारांश", "crop_suitability": "फसल उपयुक्तता", "analysis": "विश्लेषण",
        "key_concerns": "मुख्य चिंताएं", "management_tips": "प्रबंधन सुझाव", "references": "संदर्भ",
        "fert_recs": "उर्वरक सिफारिशें", "download_report": "रिपोर्ट डाउनलोड करें",
        "fert_title": "उर्वरक उत्पाद और लागत कैलकुलेटर", "need_report": "पहले मिट्टी विश्लेषण पेज से रिपोर्ट बनाएं।",
        "chat_title": "AI मिट्टी सलाह चैटबॉट", "quick_questions": "त्वरित प्रश्न:", "send": "भेजें", "clear_chat": "चैट साफ करें",
        "vocab_title": "कृषि शब्दावली", "search_term": "शब्द खोजें...",
    },
    "Kannada": {
        "settings": "ಸೆಟ್ಟಿಂಗ್‌ಗಳು", "select_language": "ಭಾಷೆ ಆಯ್ಕೆಮಾಡಿ", "navigation": "ನ್ಯಾವಿಗೇಶನ್", "go_to": "ಹೋಗಿ",
        "page_soil": "ಮಣ್ಣು ವಿಶ್ಲೇಷಣೆ", "page_fertiliser": "ರಸಗೊಬ್ಬರ ಕ್ಯಾಲ್ಕುಲೇಟರ್", "page_chat": "AI ಚಾಟ್‌ಬಾಟ್", "page_vocab": "ಪದಕೋಶ",
        "soil_title": "AI ಆಧಾರಿತ ಮಣ್ಣು ವರದಿ", "soil_subtitle": "ಮಣ್ಣು ಪರೀಕ್ಷೆಯ ಮೌಲ್ಯಗಳನ್ನು ನೀಡಿ ಆರೋಗ್ಯ ವರದಿ ಮತ್ತು ರಸಗೊಬ್ಬರ ಸಲಹೆ ಪಡೆಯಿರಿ",
        "basic_info": "ಮೂಲ ಕೃಷಿ ಮಾಹಿತಿ", "crop": "ಬೆಳೆಯಬೇಕಾದ ಬೆಳೆ *", "soil_type": "ಮಣ್ಣಿನ ಪ್ರಕಾರ", "state": "ರಾಜ್ಯ / ಪ್ರದೇಶ",
        "farm_size": "ಜಮೀನಿನ ಗಾತ್ರ (ಎಕರೆ)", "season": "ಋತು", "primary_params": "ಪ್ರಾಥಮಿಕ ಮಣ್ಣು ಮೌಲ್ಯಗಳು",
        "na_caption": "ಮೌಲ್ಯ ಲಭ್ಯವಿಲ್ಲದಿದ್ದರೆ 'NA' ಆಯ್ಕೆಮಾಡಿ", "macronutrients": "ಪ್ರಮುಖ ಪೋಷಕಾಂಶಗಳು (kg/ha)",
        "secondary_nutrients": "ದ್ವಿತೀಯ ಪೋಷಕಾಂಶಗಳು (meq/100g)", "micronutrients": "ಸೂಕ್ಷ್ಮ ಪೋಷಕಾಂಶಗಳು (ppm) - ಐಚ್ಛಿಕ",
        "leave_na": "ಪರೀಕ್ಷಿಸದಿದ್ದರೆ 'NA' ಆಗಿರಲಿ", "generate_report": "ಮಣ್ಣು ಆರೋಗ್ಯ ವರದಿ ರಚಿಸಿ",
        "validation_error": "ವರದಿ ರಚಿಸುವ ಮೊದಲು ಈ ಮಣ್ಣು ಮೌಲ್ಯಗಳನ್ನು ಸರಿಪಡಿಸಿ:", "report_title": "ಮಣ್ಣು ಆರೋಗ್ಯ ವರದಿ",
        "overall_rating": "ಒಟ್ಟು ಮೌಲ್ಯಮಾಪನ", "summary": "ಸಾರಾಂಶ", "crop_suitability": "ಬೆಳೆ ಹೊಂದಾಣಿಕೆ", "analysis": "ವಿಶ್ಲೇಷಣೆ",
        "key_concerns": "ಮುಖ್ಯ ಸಮಸ್ಯೆಗಳು", "management_tips": "ನಿರ್ವಹಣಾ ಸಲಹೆಗಳು", "references": "ಉಲ್ಲೇಖಗಳು",
        "fert_recs": "ರಸಗೊಬ್ಬರ ಶಿಫಾರಸುಗಳು", "download_report": "ವರದಿ ಡೌನ್‌ಲೋಡ್ ಮಾಡಿ",
        "fert_title": "ರಸಗೊಬ್ಬರ ಉತ್ಪನ್ನ ಮತ್ತು ವೆಚ್ಚ ಕ್ಯಾಲ್ಕುಲೇಟರ್", "need_report": "ಮೊದಲು ಮಣ್ಣು ವಿಶ್ಲೇಷಣೆ ಪುಟದಿಂದ ವರದಿ ರಚಿಸಿ.",
        "chat_title": "AI ಮಣ್ಣು ಸಲಹೆ ಚಾಟ್‌ಬಾಟ್", "quick_questions": "ತ್ವರಿತ ಪ್ರಶ್ನೆಗಳು:", "send": "ಕಳುಹಿಸಿ", "clear_chat": "ಚಾಟ್ ತೆರವುಗೊಳಿಸಿ",
        "vocab_title": "ಕೃಷಿ ಪದಕೋಶ", "search_term": "ಪದ ಹುಡುಕಿ...",
    },
}


def t(key):
    lang = LANGUAGES.get(st.session_state.get("selected_language", "English"), "English")
    dynamic_text = st.session_state.get("ui_translations", {}).get(lang, {})
    return dynamic_text.get(key, UI_TEXT.get(lang, {}).get(key, UI_TEXT["English"].get(key, key)))


def ensure_ui_language(language):
    """Translate UI labels once per session for languages without static labels."""
    lang = LANGUAGES.get(language, "English")
    if lang == "English":
        return
    if lang in st.session_state.get("ui_translations", {}):
        return

    google_translated = translate_ui_with_google(lang)
    if google_translated:
        st.session_state.ui_translations[lang] = google_translated
        return

    try:
        prompt = f"""Translate this JSON object of Streamlit UI labels to {lang}.
Keep JSON keys unchanged. Return only valid JSON.

{json.dumps(UI_TEXT["English"], ensure_ascii=False)}"""
        response = get_groq_client().chat.completions.create(
            model="llama-3.1-8b-instant",
            max_tokens=2500,
            response_format={"type": "json_object"},
            messages=[{"role": "user", "content": prompt}]
        )
        translated = parse_report_json(response_text(response))
        if isinstance(translated, dict):
            st.session_state.ui_translations[lang] = {
                key: str(translated.get(key, value))
                for key, value in UI_TEXT["English"].items()
            }
    except Exception:
        st.session_state.ui_translations[lang] = UI_TEXT.get(lang, UI_TEXT["English"]).copy()


def translate_ui_with_google(lang):
    """Use Google Translator via deep-translator when the optional package is installed."""
    target_codes = {
        "Hindi": "hi",
        "Tamil": "ta",
        "Telugu": "te",
        "Kannada": "kn",
        "Marathi": "mr",
        "Bengali": "bn",
        "Gujarati": "gu",
        "Punjabi": "pa",
        "Odia": "or",
        "Malayalam": "ml",
    }
    target = target_codes.get(lang)
    if not target:
        return None

    try:
        from deep_translator import GoogleTranslator
    except ImportError:
        return None

    translator = GoogleTranslator(source="en", target=target)
    translated = {}
    for key, value in UI_TEXT["English"].items():
        translated[key] = translator.translate(value)
    return translated


CROPS = [
    "Rice", "Wheat", "Maize", "Cotton", "Sugarcane", "Soybean",
    "Groundnut", "Sunflower", "Mustard", "Chickpea", "Pigeon Pea",
    "Black Gram", "Green Gram", "Lentil", "Potato", "Tomato",
    "Onion", "Banana", "Mango", "Coconut", "Other"
]

SOIL_TYPES = ["Sandy", "Loamy", "Clay", "Silt", "Sandy Loam", "Clay Loam", "Silty Clay", "Other"]

FERTILISER_PRODUCTS = {
    "Nitrogen (N)": [
        {"name": "Urea (46% N)", "n_content": 0.46, "price_per_kg": 6.5},
        {"name": "Ammonium Sulphate (21% N)", "n_content": 0.21, "price_per_kg": 18},
        {"name": "Calcium Ammonium Nitrate (25% N)", "n_content": 0.25, "price_per_kg": 22},
    ],
    "Phosphorus (P)": [
        {"name": "DAP - Di-Ammonium Phosphate (46% P)", "p_content": 0.46, "price_per_kg": 27},
        {"name": "SSP - Single Super Phosphate (16% P)", "p_content": 0.16, "price_per_kg": 8},
        {"name": "TSP - Triple Super Phosphate (46% P)", "p_content": 0.46, "price_per_kg": 30},
    ],
    "Potassium (K)": [
        {"name": "MOP - Muriate of Potash (60% K)", "k_content": 0.60, "price_per_kg": 17},
        {"name": "SOP - Sulphate of Potash (50% K)", "k_content": 0.50, "price_per_kg": 32},
    ],
    "Organic": [
        {"name": "Vermicompost", "npk": "1.5-0.5-1.0", "price_per_kg": 8},
        {"name": "FYM (Farm Yard Manure)", "npk": "0.5-0.2-0.5", "price_per_kg": 2},
        {"name": "Neem Cake", "npk": "5.0-1.0-1.5", "price_per_kg": 25},
    ]
}

VOCABULARY = {
    "pH": {
        "definition": "Measure of soil acidity or alkalinity on a scale of 0–14. pH 7 is neutral; below 7 is acidic; above 7 is alkaline.",
        "ideal_range": "6.0–7.5 for most crops"
    },
    "NPK": {
        "definition": "Nitrogen (N), Phosphorus (P), and Potassium (K) — the three primary macronutrients essential for plant growth.",
        "ideal_range": "Varies by crop"
    },
    "Organic Carbon (OC)": {
        "definition": "The carbon fraction in organic matter. High OC improves soil structure, water retention, and microbial activity.",
        "ideal_range": "> 0.75% (Medium: 0.5–0.75%, Low: < 0.5%)"
    },
    "EC (Electrical Conductivity)": {
        "definition": "Measures the concentration of salts in the soil. High EC can inhibit plant growth due to osmotic stress.",
        "ideal_range": "< 1.0 dS/m (Non-saline)"
    },
    "CEC (Cation Exchange Capacity)": {
        "definition": "Ability of the soil to hold positively charged nutrient ions. Higher CEC means better nutrient retention.",
        "ideal_range": "10–20 meq/100g (Medium)"
    },
    "Macronutrients": {
        "definition": "Nutrients required in large amounts: Nitrogen (N), Phosphorus (P), Potassium (K), Calcium (Ca), Magnesium (Mg), Sulphur (S).",
        "ideal_range": "N/A"
    },
    "Micronutrients": {
        "definition": "Nutrients required in trace amounts: Zinc (Zn), Iron (Fe), Manganese (Mn), Copper (Cu), Boron (B), Molybdenum (Mo).",
        "ideal_range": "Varies by element"
    },
    "Urea": {
        "definition": "Most commonly used nitrogen fertiliser containing 46% nitrogen. Cheap and widely available.",
        "ideal_range": "N/A"
    },
    "DAP": {
        "definition": "Di-Ammonium Phosphate — granular fertiliser with 18% N and 46% P₂O₅. Good starter fertiliser.",
        "ideal_range": "N/A"
    },
    "MOP": {
        "definition": "Muriate of Potash — potassium chloride with 60% K₂O. Primary source of potassium.",
        "ideal_range": "N/A"
    },
    "SSP": {
        "definition": "Single Super Phosphate — contains 16% P₂O₅ and 11% sulphur. Economical phosphorus source.",
        "ideal_range": "N/A"
    },
    "Soil Texture": {
        "definition": "Proportion of sand, silt, and clay particles. Determines water-holding capacity and aeration.",
        "ideal_range": "Loam or Sandy Loam preferred"
    },
    "Vermicompost": {
        "definition": "Organic fertiliser produced by earthworm decomposition of organic matter. Rich in micronutrients and beneficial microbes.",
        "ideal_range": "N/A"
    },
    "Basal Dose": {
        "definition": "Fertiliser applied to soil before or at the time of sowing/planting to provide nutrients during early growth.",
        "ideal_range": "N/A"
    },
    "Top Dressing": {
        "definition": "Fertiliser applied to the soil surface around growing plants during the crop growth period.",
        "ideal_range": "N/A"
    },
    "Leaching": {
        "definition": "Movement of soluble nutrients (especially nitrates) downward through soil with water, causing nutrient loss.",
        "ideal_range": "N/A"
    },
    "Soil Amendment": {
        "definition": "Any material added to soil to improve its physical or chemical properties — e.g., lime to raise pH, gypsum to improve structure.",
        "ideal_range": "N/A"
    },
}

# ─────────────────────────────────────────────
# Session state init
# ─────────────────────────────────────────────
for key, val in {
    "report_generated": False,
    "soil_report": "",
    "fert_data": [],
    "chat_history": [],
    "soil_inputs": {},
    "selected_language": "English",
    "report_language": None,
    "ui_translations": {},
}.items():
    if key not in st.session_state:
        st.session_state[key] = val


# ─────────────────────────────────────────────
# Helper functions
# ─────────────────────────────────────────────
def safe_float(val):
    """Return float or None for NA values."""
    if val in [None, "NA", "", "N/A"]:
        return None
    try:
        return float(val)
    except Exception:
        return None


def validate_soil_inputs(inputs):
    """Return blocking validation errors for impossible or unsafe soil values."""
    required_fields = {
        "crop": "Crop to be grown",
        "soil_type": "Soil type",
        "state": "State / region",
        "farm_size": "Farm size",
        "season": "Season",
    }

    errors = []
    for key, label in required_fields.items():
        value = inputs.get(key)
        if value in (None, "", "NA", "N/A"):
            errors.append(f"{label}: this information is required for the soil report.")

    farm_size = safe_float(inputs.get("farm_size"))
    if farm_size is not None and farm_size <= 0:
        errors.append("Farm size: enter a value greater than 0 acres.")

    checks = {
        "ph": ("pH", 3.5, 10.0, "Most agricultural soils are roughly pH 3.5 to 10.0. Values outside this range usually mean a typo or lab/unit error."),
        "ec": ("EC (dS/m)", 0.0, 20.0, "EC cannot be negative; values above 20 dS/m are extreme and should be verified."),
        "organic_carbon": ("Organic Carbon (%)", 0.0, 10.0, "Organic carbon must be a percentage and is normally below 10%."),
        "nitrogen": ("Nitrogen (kg/ha)", 0.0, 2000.0, "Nitrogen must be entered as kg/ha."),
        "phosphorus": ("Phosphorus (kg/ha)", 0.0, 1000.0, "Phosphorus must be entered as kg/ha."),
        "potassium": ("Potassium (kg/ha)", 0.0, 2000.0, "Potassium must be entered as kg/ha."),
        "calcium": ("Calcium (meq/100g)", 0.0, 100.0, "Calcium must be entered as meq/100g."),
        "magnesium": ("Magnesium (meq/100g)", 0.0, 100.0, "Magnesium must be entered as meq/100g."),
    }

    for key, (label, low, high, help_text) in checks.items():
        raw = inputs.get(key)
        if raw in (None, "", "NA", "N/A"):
            continue
        value = safe_float(raw)
        if value is None:
            errors.append(f"{label}: enter a number or NA.")
        elif value < low or value > high:
            errors.append(f"{label}: {value:g} is outside the valid range {low:g}-{high:g}. {help_text}")
    return errors


def build_soil_summary(inputs):
    """Build a concise text summary of soil inputs for the LLM."""
    lines = []
    field_labels = {
        "crop": "Crop", "soil_type": "Soil Type", "farm_size": "Farm Size (acres)",
        "state": "State/Region", "season": "Season",
        "ph": "pH", "nitrogen": "Nitrogen (kg/ha)", "phosphorus": "Phosphorus (kg/ha)",
        "potassium": "Potassium (kg/ha)", "organic_carbon": "Organic Carbon (%)",
        "ec": "EC (dS/m)", "zinc": "Zinc (ppm)", "iron": "Iron (ppm)",
        "manganese": "Manganese (ppm)", "copper": "Copper (ppm)",
        "boron": "Boron (ppm)", "sulphur": "Sulphur (ppm)",
        "calcium": "Calcium (meq/100g)", "magnesium": "Magnesium (meq/100g)",
    }
    for key, label in field_labels.items():
        v = inputs.get(key)
        if v and v != "NA":
            lines.append(f"{label}: {v}")
    return "\n".join(lines) if lines else "No soil data provided."


def classify_value(value, low, high):
    if value is None:
        return "Not provided"
    if value < low:
        return "Deficient"
    if value > high:
        return "Excess"
    return "Adequate"


def deterministic_macronutrient_analysis(inputs):
    """Return N-P-K text that cannot contradict app-calculated recommendations."""
    thresholds = {
        "nitrogen": ("Nitrogen", 140, 280),
        "phosphorus": ("Phosphorus", 10, 25),
        "potassium": ("Potassium", 100, 280),
    }
    parts = []
    recs = {rec["nutrient"]: rec for rec in deterministic_fertiliser_recommendations(inputs)}
    for key, (label, low, high) in thresholds.items():
        value = safe_float(inputs.get(key))
        status = classify_value(value, low, high)
        value_text = "not provided" if value is None else f"{value:g} kg/ha"
        rec = recs.get(label, {})
        dose = rec.get("recommended_dose_kg_per_ha")
        if status == "Deficient":
            parts.append(f"{label} is deficient at {value_text}; the app-calculated dose is {dose:g} kg/ha.")
        elif status == "Adequate":
            parts.append(f"{label} is adequate at {value_text}; the app-calculated maintenance dose is {dose:g} kg/ha.")
        elif status == "Excess":
            parts.append(f"{label} is excess at {value_text}; avoid additional application until retesting.")
        else:
            parts.append(f"{label} was not provided; the app shows an estimate only and final dosing should be confirmed with a soil test.")
    return " ".join(parts)


def deterministic_nutrient_concerns(inputs):
    """Return N-P-K concerns using the same statuses shown in the fertiliser table."""
    concerns = []
    for rec in deterministic_fertiliser_recommendations(inputs):
        status = rec["status"]
        if status in ("Deficient", "Excess"):
            concerns.append(f"{rec['nutrient']} is {status.lower()}.")
    return concerns


def deterministic_fertiliser_recommendations(inputs):
    """Build conservative N-P-K recommendations from measured soil values."""
    nutrient_rules = [
        {
            "key": "nitrogen",
            "nutrient": "Nitrogen",
            "low": 140,
            "high": 280,
            "deficient_dose": 120,
            "maintenance_dose": 60,
            "timing": "Basal dose plus 2-3 split applications during active crop growth",
            "method": "Use urea or another locally recommended nitrogen source in split doses; avoid applying all nitrogen at sowing.",
        },
        {
            "key": "phosphorus",
            "nutrient": "Phosphorus",
            "low": 10,
            "high": 25,
            "deficient_dose": 60,
            "maintenance_dose": 30,
            "timing": "At sowing or transplanting as a basal application",
            "method": "Apply through DAP, SSP, or other locally recommended phosphorus source and incorporate into soil.",
        },
        {
            "key": "potassium",
            "nutrient": "Potassium",
            "low": 100,
            "high": 280,
            "deficient_dose": 60,
            "maintenance_dose": 30,
            "timing": "Basal application, with splitting where local rice guidance recommends it",
            "method": "Apply through MOP or another locally recommended potassium source and incorporate into soil.",
        },
    ]

    rows = []
    for rule in nutrient_rules:
        value = safe_float(inputs.get(rule["key"]))
        status = classify_value(value, rule["low"], rule["high"])
        if status == "Deficient" or status == "Not provided":
            dose = rule["deficient_dose"]
        elif status == "Adequate":
            dose = rule["maintenance_dose"]
        else:
            dose = 0

        if status == "Excess":
            notes = "Avoid additional application until a fresh soil test confirms the level has reduced."
        elif status == "Not provided":
            notes = "Estimate only because this nutrient value was not provided; confirm with a soil test before final dosing."
        else:
            notes = "Conservative app-calculated estimate. Confirm final crop dose with local KVK or agriculture officer."

        rows.append({
            "nutrient": rule["nutrient"],
            "status": status,
            "recommended_dose_kg_per_ha": dose,
            "timing": rule["timing"],
            "method": rule["method"],
            "notes": notes,
        })
    return rows


def local_report(inputs):
    """Generate a deterministic report when the external AI API is unavailable."""
    crop = inputs.get("crop", "selected crop")
    ph = safe_float(inputs.get("ph"))
    nitrogen = safe_float(inputs.get("nitrogen"))
    phosphorus = safe_float(inputs.get("phosphorus"))
    potassium = safe_float(inputs.get("potassium"))
    organic_carbon = safe_float(inputs.get("organic_carbon"))
    ec = safe_float(inputs.get("ec"))

    ph_status = "Not provided"
    if ph is not None:
        if ph < 4.5:
            ph_status = "Extremely acidic"
        elif ph < 5.5:
            ph_status = "Strongly acidic"
        elif ph > 8.0:
            ph_status = "Alkaline"
        else:
            ph_status = "Suitable"

    nutrient_rows = deterministic_fertiliser_recommendations(inputs)

    concerns = []
    if ph_status in ("Extremely acidic", "Strongly acidic", "Alkaline"):
        concerns.append(f"Soil pH is {ph_status.lower()}.")
    for rec in nutrient_rows:
        nutrient = rec["nutrient"]
        status = rec["status"]
        if status in ("Deficient", "Excess"):
            concerns.append(f"{nutrient} is {status.lower()}.")
    if organic_carbon is not None and organic_carbon < 0.5:
        concerns.append("Organic carbon is low.")
    if ec is not None and ec > 1.0:
        concerns.append("EC is high, indicating possible salinity stress.")

    return {
        "soil_health_report": {
            "overall_rating": "Fair" if concerns else "Good",
            "summary": (
                "This report was generated locally because the configured AI API is unavailable. "
                f"The soil is generally usable for {crop}, but the listed concerns should be corrected before or during cultivation."
            ),
            "ph_analysis": f"pH status: {ph_status}. Most crops perform best near pH 6.0 to 7.5.",
            "macronutrient_analysis": deterministic_macronutrient_analysis(inputs),
            "micronutrient_analysis": "Micronutrient values should be verified with local Soil Health Card or KVK guidance where available.",
            "organic_matter_analysis": "Add FYM, compost or green manure regularly to improve soil structure and nutrient holding capacity.",
            "key_concerns": concerns or ["No major concern detected from the provided values."],
            "management_tips": [
                "Apply fertiliser in split doses instead of one heavy application.",
                "Use well-decomposed FYM or compost before sowing.",
                "Keep irrigation consistent and avoid fertiliser application before heavy rainfall.",
                "Retest soil after harvest to update fertiliser planning.",
                "Confirm final field doses with a local agriculture officer or KVK.",
            ],
        },
        "fertiliser_recommendations": nutrient_rows,
        "crop_suitability": f"{crop} suitability should be confirmed with local climate, irrigation and variety selection.",
        "agronomic_references": [
            "ICAR fertiliser recommendation principles",
            "FAO soil health guidance",
            "Soil Health Card scheme norms, Government of India",
        ],
    }


def generate_report(inputs, language):
    lang = LANGUAGES.get(language, "English")
    soil_summary = build_soil_summary(inputs)

    prompt = f"""You are an expert agronomist and soil scientist. Analyze the following soil test data and provide a comprehensive soil health report and fertiliser recommendations.

SOIL DATA:
{soil_summary}

Please respond ENTIRELY in {lang} language (if not English, translate all content including headings).

Provide your response in the following JSON format:
{{
  "soil_health_report": {{
    "overall_rating": "<Excellent/Good/Fair/Poor>",
    "summary": "<2-3 sentence overall assessment>",
    "ph_analysis": "<analysis of pH and its impact>",
    "macronutrient_analysis": "<N, P, K status and issues>",
    "micronutrient_analysis": "<micronutrient status>",
    "organic_matter_analysis": "<organic carbon / soil health>",
    "key_concerns": ["<concern 1>", "<concern 2>"],
    "management_tips": ["<tip 1>", "<tip 2>", "<tip 3>", "<tip 4>", "<tip 5>"]
  }},
  "fertiliser_recommendations": [
    {{
      "nutrient": "<Nutrient name>",
      "status": "<Deficient/Adequate/Excess>",
      "recommended_dose_kg_per_ha": <number or null>,
      "timing": "<When to apply>",
      "method": "<How to apply>",
      "notes": "<Important notes>"
    }}
  ],
  "crop_suitability": "<Assessment of suitability for the specified crop>",
  "agronomic_references": [
    "<Reference 1 from ICAR/FAO/State Agriculture Dept>",
    "<Reference 2>",
    "<Reference 3>"
  ]
}}

Base your recommendations on:
1. ICAR (Indian Council of Agricultural Research) fertiliser dose guidelines
2. FAO World Soil Database norms
3. State Agricultural University recommendations for the region
4. Soil Health Card scheme norms (Government of India)

Important validation and interpretation rules:
- Do not describe pH below 4.5 as slightly acidic; call it extremely acidic and advise verification.
- Treat very small N, P, K, Ca, or Mg values as severe deficiencies or possible unit/reporting errors.
- If any value appears implausible, explicitly say it should be rechecked before final fertiliser dosing.

Only include valid JSON - no markdown fences, no extra text outside the JSON object.
Do not insert raw line breaks inside JSON string values; keep each value as a single JSON-safe string."""

    with st.spinner("🧪 Analyzing soil data..."):
        try:
            response = get_groq_client().chat.completions.create(
                model="llama-3.1-8b-instant",
                max_tokens=4000,
                response_format={"type": "json_object"},
                messages=[{"role": "user", "content": prompt}]
            )
        except Exception as exc:
            st.warning(f"AI API unavailable, using local fallback report. Details: {exc}")
            return normalize_report_data(local_report(inputs), inputs)

    raw = response_text(response)
    try:
        return normalize_report_data(parse_report_json(raw), inputs)
    except Exception as exc:
        st.warning(f"AI response was not valid JSON, using local fallback report. Details: {exc}")
        return normalize_report_data(local_report(inputs), inputs)


def calculate_fertiliser_products(fert_recs, farm_size_acres):
    """Convert nutrient kg/ha recommendations to product quantities and costs."""
    farm_size_ha = farm_size_acres * 0.4047
    results = []

    nutrient_map = {
        "Nitrogen": "Nitrogen (N)",
        "Phosphorus": "Phosphorus (P)",
        "Potassium": "Potassium (K)",
    }

    for rec in fert_recs:
        nutrient_name = rec.get("nutrient", "")
        dose = as_number_or_none(rec.get("recommended_dose_kg_per_ha"))
        if dose is None or rec.get("status") == "Adequate":
            continue

        matched_key = None
        for k in nutrient_map:
            if k.lower() in nutrient_name.lower():
                matched_key = nutrient_map[k]
                break

        if matched_key and matched_key in FERTILISER_PRODUCTS:
            products = FERTILISER_PRODUCTS[matched_key]
            for prod in products[:2]:
                content_key = [k for k in prod if "content" in k]
                if content_key:
                    content = prod[content_key[0]]
                    qty_per_ha = dose / content
                    total_qty = qty_per_ha * farm_size_ha
                    total_cost = total_qty * prod["price_per_kg"]
                    results.append({
                        "Nutrient": nutrient_name,
                        "Product": prod["name"],
                        "Qty/ha (kg)": round(qty_per_ha, 1),
                        "Total Qty (kg)": round(total_qty, 1),
                        "Rate (₹/kg)": prod["price_per_kg"],
                        "Est. Cost (₹)": round(total_cost),
                    })

    return results


def show_cost_breakdown_chart(chart_df):
    """Render a readable product cost chart for the fertiliser calculator."""
    if chart_df.empty:
        return

    cost_col = next((col for col in chart_df.columns if col.startswith("Est. Cost")), None)
    if cost_col is None:
        return

    plot_df = chart_df.copy()
    plot_df[cost_col] = pd.to_numeric(plot_df[cost_col], errors="coerce").fillna(0)
    plot_df = plot_df[plot_df[cost_col] > 0].sort_values(cost_col, ascending=True)
    if plot_df.empty:
        st.info("No product costs available to chart.")
        return

    fig_height = max(3.2, 0.55 * len(plot_df) + 1.2)
    fig, ax = plt.subplots(figsize=(11, fig_height))
    bars = ax.barh(plot_df["Product"], plot_df[cost_col], color="#1f8f4a")

    ax.set_xlabel("Estimated Cost (Rs.)")
    ax.set_ylabel("Product")
    ax.set_title("")
    ax.grid(axis="x", linestyle="--", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    max_cost = float(plot_df[cost_col].max())
    ax.set_xlim(0, max_cost * 1.18)
    for bar, value in zip(bars, plot_df[cost_col]):
        ax.text(
            bar.get_width() + max_cost * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"Rs. {value:,.0f}",
            va="center",
            fontsize=10,
        )

    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def chat_with_advisor(user_msg, history, soil_context, language):
    lang = LANGUAGES.get(language, "English")
    system_prompt = f"""You are a friendly and knowledgeable agricultural advisor (Krishi Sahayak) helping Indian farmers.
You have access to the farmer's soil report and fertiliser recommendations as context.

FARMER'S SOIL & REPORT CONTEXT:
{soil_context}

Rules:
- Always respond in {lang} language
- Use simple, farmer-friendly language (avoid too much technical jargon)
- Be specific and practical in your advice
- If you reference quantities, make them practical (e.g., bags of urea, not just kg)
- Keep responses concise (3-5 sentences usually enough)
- Be warm and encouraging"""

    messages = [{"role": "system", "content": system_prompt}]
    for h in history:
        messages.append({"role": h["role"], "content": h["content"]})
    messages.append({"role": "user", "content": user_msg})

    try:
        response = get_groq_client().chat.completions.create(
            model="llama-3.1-8b-instant",
            max_tokens=800,
            messages=messages  # type: ignore[arg-type]
        )
        return response_text(response)
    except Exception:
        return (
            "The AI chat service is currently unavailable because the configured API key has no access or credits. "
            "Please use the generated soil report and fertiliser table, or configure a valid API key."
        )


def translate_vocab(term_data, language):
    lang = LANGUAGES.get(language, "English")
    if lang == "English":
        return term_data
    prompt = f"""Translate the following agricultural glossary entry to {lang}. 
Return ONLY the translated JSON, no extra text.

{json.dumps(term_data, ensure_ascii=False)}"""
    try:
        response = get_groq_client().chat.completions.create(
            model="llama-3.1-8b-instant",
            max_tokens=300,
            messages=[{"role": "user", "content": prompt}]
        )
        return parse_report_json(response_text(response))
    except Exception:
        return term_data


# ─────────────────────────────────────────────
def build_downloadable_report(data, inputs):
    """Create a portable Markdown report for download."""
    report = data.get("soil_health_report", {})
    fert_recs = data.get("fertiliser_recommendations", [])
    references = data.get("agronomic_references", [])

    lines = [
        f"# {t('report_title')}",
        "",
        "## Farm Details",
        f"- Crop: {inputs.get('crop', 'N/A')}",
        f"- Soil Type: {inputs.get('soil_type') or 'N/A'}",
        f"- State / Region: {inputs.get('state') or 'N/A'}",
        f"- Farm Size: {inputs.get('farm_size', 'N/A')} acres",
        f"- Season: {inputs.get('season') or 'N/A'}",
        "",
        f"## {t('summary')}",
        str(report.get("summary", "")),
        "",
        f"## {t('analysis')}",
        f"### {t('ph_analysis')}",
        str(report.get("ph_analysis", "")),
        "",
        f"### {t('macro_analysis')}",
        str(report.get("macronutrient_analysis", "")),
        "",
        f"### {t('micro_analysis')}",
        str(report.get("micronutrient_analysis", "")),
        "",
        f"### {t('organic_matter')}",
        str(report.get("organic_matter_analysis", "")),
        "",
        f"## {t('key_concerns')}",
    ]

    lines.extend([f"- {item}" for item in as_list(report.get("key_concerns"))])
    lines.extend(["", f"## {t('management_tips')}"])
    lines.extend([f"{idx}. {item}" for idx, item in enumerate(as_list(report.get("management_tips")), 1)])
    lines.extend(["", f"## {t('fert_recs')}"])

    for rec in fert_recs:
        lines.extend([
            f"### {rec.get('nutrient', 'Nutrient')}",
            f"- Status: {rec.get('status', 'N/A')}",
            f"- Dose: {rec.get('recommended_dose_kg_per_ha', 'N/A')} kg/ha",
            f"- Timing: {rec.get('timing', 'N/A')}",
            f"- Method: {rec.get('method', 'N/A')}",
            f"- Notes: {rec.get('notes', 'N/A')}",
            "",
        ])

    lines.append(f"## {t('references')}")
    lines.extend([f"- {ref}" for ref in references])
    return "\n".join(lines).strip() + "\n"


# Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    st.image("assets/logo.png", use_container_width=True)
    st.markdown(f"## ⚙️ {t('settings')}")

    language_options = list(LANGUAGES.keys())
    current_language = st.session_state.get("selected_language", "English")
    if current_language not in language_options:
        current_language = "English"

    selected_language = st.selectbox(
        f"🌐 {t('select_language')}",
        language_options,
        index=language_options.index(current_language),
        key="language_selector",
        help=t("language_help")
    )

    previous_language = st.session_state.selected_language
    if selected_language != previous_language:
        st.session_state.selected_language = selected_language
        ensure_ui_language(selected_language)
        st.session_state.chat_history = []
        if st.session_state.report_generated and st.session_state.soil_inputs:
            with st.spinner(f"Updating report language to {LANGUAGES[selected_language]}..."):
                refreshed_report = generate_report(st.session_state.soil_inputs, selected_language)
                st.session_state.soil_report_data = refreshed_report
                farm_size_val = float(st.session_state.soil_inputs.get("farm_size") or 1.0)
                st.session_state.fert_data = calculate_fertiliser_products(
                    refreshed_report.get("fertiliser_recommendations", []), farm_size_val
                )
                st.session_state.report_language = selected_language
        st.rerun()

    selected_language = st.session_state.selected_language
    ensure_ui_language(selected_language)

    api_key_ok, api_key_message = get_api_key_status()
    if api_key_ok:
        st.caption(f"✅ {api_key_message}")
    else:
        st.warning(api_key_message)

    st.markdown("---")
    st.markdown(f"### 📚 {t('navigation')}")
    page = st.radio(
        t("go_to"),
        ["soil", "fertiliser", "chat", "vocab"],
        format_func=lambda key: {
            "soil": f"🌱 {t('page_soil')}",
            "fertiliser": f"💊 {t('page_fertiliser')}",
            "chat": f"🤖 {t('page_chat')}",
            "vocab": f"📖 {t('page_vocab')}",
        }[key],
        label_visibility="collapsed"
    )
    st.markdown("---")
    st.markdown(
        """<div class='sidebar-footer'>
        <b>Data Sources</b><br>
        🔬 ICAR-NBSS&LUP<br>
        🌍 FAO World Soil DB<br>
        🇮🇳 Soil Health Card Portal<br>
        📊 UCI Crop Dataset
        </div>""",
        unsafe_allow_html=True
    )

# ─────────────────────────────────────────────
# PAGE 1: Soil Analysis
# ─────────────────────────────────────────────
if page == "soil":
    st.markdown(f"<h1 class='main-title'>🌱 {t('soil_title')}</h1>", unsafe_allow_html=True)
    st.markdown(f"<p class='subtitle'>{t('soil_subtitle')}</p>", unsafe_allow_html=True)

    with st.form("soil_form"):
        st.markdown(f"### 🌾 {t('basic_info')}")
        col1, col2, col3 = st.columns(3)
        with col1:
            crop = st.selectbox(t("crop"), CROPS)
        with col2:
            soil_type_opts = ["NA"] + SOIL_TYPES
            soil_type = st.selectbox(t("soil_type"), soil_type_opts)
        with col3:
            state = st.text_input(t("state"), placeholder=t("state_placeholder"))

        col4, col5 = st.columns(2)
        with col4:
            farm_size = st.number_input(t("farm_size"), min_value=0.1, value=1.0, step=0.5)
        with col5:
            season_opts = ["Kharif (June-Nov)", "Rabi (Nov-Apr)", "Zaid (Apr-Jun)", "Year-round", "NA"]
            season = st.selectbox(t("season"), season_opts)

        st.markdown("---")
        st.markdown(f"### 🧪 {t('primary_params')}")
        st.caption(f"💡 {t('na_caption')}")

        col1, col2, col3 = st.columns(3)
        with col1:
            ph_input = st.text_input("pH", value="NA", help=t("ph_help"))
        with col2:
            ec_input = st.text_input("EC (dS/m)", value="NA", help=t("ec_help"))
        with col3:
            oc_input = st.text_input("Organic Carbon (%)", value="NA", help=t("oc_help"))

        st.markdown(f"#### {t('macronutrients')}")
        col1, col2, col3 = st.columns(3)
        with col1:
            n_input = st.text_input("Nitrogen (N)", value="NA")
        with col2:
            p_input = st.text_input("Phosphorus (P)", value="NA")
        with col3:
            k_input = st.text_input("Potassium (K)", value="NA")

        st.markdown(f"#### {t('secondary_nutrients')}")
        col1, col2 = st.columns(2)
        with col1:
            ca_input = st.text_input("Calcium (Ca)", value="NA")
        with col2:
            mg_input = st.text_input("Magnesium (Mg)", value="NA")

        st.markdown("---")
        with st.expander(f"🔬 {t('micronutrients')}"):
            st.caption(t("leave_na"))
            col1, col2, col3 = st.columns(3)
            with col1:
                zn_input = st.text_input("Zinc (Zn)", value="NA")
                fe_input = st.text_input("Iron (Fe)", value="NA")
            with col2:
                mn_input = st.text_input("Manganese (Mn)", value="NA")
                cu_input = st.text_input("Copper (Cu)", value="NA")
            with col3:
                b_input = st.text_input("Boron (B)", value="NA")
                s_input = st.text_input("Sulphur (S) ppm", value="NA")

        submitted = st.form_submit_button(f"🔍 {t('generate_report')}", use_container_width=True, type="primary")

    if submitted:
        inputs = {
            "crop": crop, "soil_type": soil_type if soil_type != "NA" else None,
            "state": state, "farm_size": farm_size,
            "season": season if season != "NA" else None,
            "ph": ph_input, "ec": ec_input, "organic_carbon": oc_input,
            "nitrogen": n_input, "phosphorus": p_input, "potassium": k_input,
            "calcium": ca_input, "magnesium": mg_input,
            "zinc": zn_input, "iron": fe_input,
            "manganese": mn_input, "copper": cu_input,
            "boron": b_input, "sulphur": s_input,
        }
        st.session_state.soil_inputs = inputs

        validation_errors = validate_soil_inputs(inputs)
        if validation_errors:
            st.session_state.report_generated = False
            st.error(t("validation_error"))
            for error in validation_errors:
                st.write(f"- {error}")
        else:
            try:
                result = generate_report(inputs, selected_language)
                st.session_state.soil_report_data = result
                st.session_state.report_generated = True
                st.session_state.report_language = selected_language
                farm_size_val = float(farm_size) if farm_size else 1.0
                fert_data = calculate_fertiliser_products(
                    result.get("fertiliser_recommendations", []), farm_size_val
                )
                st.session_state.fert_data = fert_data
            except Exception as e:
                st.error(f"Error generating report: {e}")

    if st.session_state.report_generated and "soil_report_data" in st.session_state:
        data = st.session_state.soil_report_data
        report = data.get("soil_health_report", {})
        fert_recs = data.get("fertiliser_recommendations", [])
        references = data.get("agronomic_references", [])
        crop_suitability = data.get("crop_suitability", "")

        st.markdown("---")
        st.markdown(f"## 📋 {t('report_title')}")

        rating = report.get("overall_rating", "Fair")
        rating_colors = {"Excellent": "#2d6a4f", "Good": "#52b788", "Fair": "#f4a261", "Poor": "#e63946"}
        color = rating_colors.get(rating, "#888")
        st.markdown(
            f"<div class='rating-badge' style='background:{color}'>{t('overall_rating')}: {rating}</div>",
            unsafe_allow_html=True
        )

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("<div class='info-card'>", unsafe_allow_html=True)
            st.markdown(f"**📊 {t('summary')}**")
            st.write(report.get("summary", ""))
            st.markdown("</div>", unsafe_allow_html=True)
        with col2:
            st.markdown("<div class='info-card'>", unsafe_allow_html=True)
            st.markdown(f"**🌾 {t('crop_suitability')}**")
            st.write(crop_suitability)
            st.markdown("</div>", unsafe_allow_html=True)

        tab1, tab2, tab3, tab4 = st.tabs([f"🧪 {t('analysis')}", f"⚠️ {t('key_concerns')}", f"💡 {t('management_tips')}", f"📚 {t('references')}"])

        with tab1:
            col1, col2 = st.columns(2)
            with col1:
                st.markdown(f"**{t('ph_analysis')}**")
                st.info(report.get("ph_analysis", ""))
                st.markdown(f"**{t('organic_matter')}**")
                st.info(report.get("organic_matter_analysis", ""))
            with col2:
                st.markdown(f"**{t('macro_analysis')}**")
                st.info(report.get("macronutrient_analysis", ""))
                st.markdown(f"**{t('micro_analysis')}**")
                st.info(report.get("micronutrient_analysis", ""))

        with tab2:
            for c in report.get("key_concerns", []):
                st.markdown(f"<div class='concern-item'>⚠️ {c}</div>", unsafe_allow_html=True)

        with tab3:
            for i, tip in enumerate(report.get("management_tips", []), 1):
                st.markdown(f"<div class='tip-item'>✅ **Tip {i}:** {tip}</div>", unsafe_allow_html=True)

        with tab4:
            for ref in references:
                st.markdown(f"📌 {ref}")

        st.markdown("---")
        st.markdown(f"## 🌿 {t('fert_recs')}")
        if fert_recs:
            df_fert = pd.DataFrame(fert_recs)
            st.dataframe(
                df_fert,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "status": st.column_config.TextColumn("Status", width="small"),
                    "recommended_dose_kg_per_ha": st.column_config.NumberColumn("Dose (kg/ha)"),
                }
            )
        st.download_button(
            f"⬇️ {t('download_report')}",
            data=build_downloadable_report(data, st.session_state.soil_inputs),
            file_name="soil-health-report.txt",
            mime="text/plain",
            use_container_width=True,
        )

# ─────────────────────────────────────────────
# PAGE 2: Fertiliser Calculator
# ─────────────────────────────────────────────
elif page == "fertiliser":
    st.markdown(f"<h1 class='main-title'>💊 {t('fert_title')}</h1>", unsafe_allow_html=True)
    st.markdown(f"<p class='subtitle'>{t('fert_subtitle')}</p>", unsafe_allow_html=True)

    if not st.session_state.report_generated:
        st.warning(f"⚠️ {t('need_report')}")
    else:
        data = st.session_state.soil_report_data
        fert_recs = data.get("fertiliser_recommendations", [])
        inputs = st.session_state.soil_inputs
        farm_size = float(inputs.get("farm_size", 1.0))
        farm_size_ha = farm_size * 0.4047

        st.info(f"🌾 Farm: **{farm_size} acres** ({round(farm_size_ha, 2)} ha) | Crop: **{inputs.get('crop', 'N/A')}**")

        col1, col2 = st.columns(2)
        with col1:
            custom_farm_size = st.number_input(
                t("adjust_farm"), min_value=0.1, value=farm_size, step=0.5,
                help=t("adjust_farm_help")
            )

        fert_products = calculate_fertiliser_products(fert_recs, custom_farm_size)

        if fert_products:
            df_prod = pd.DataFrame(fert_products)
            st.markdown(f"### 📦 {t('recommended_products')}")
            st.dataframe(df_prod, use_container_width=True, hide_index=True)

            total_cost = df_prod["Est. Cost (₹)"].sum()
            st.markdown(
                f"<div class='cost-summary'>💰 Estimated Total Fertiliser Cost: <b>₹{total_cost:,.0f}</b> for {custom_farm_size} acres</div>",
                unsafe_allow_html=True
            )

            st.markdown(f"### 📊 {t('cost_breakdown')}")
            chart_df = (
                df_prod.groupby("Product", as_index=False)["Est. Cost (₹)"]
                .sum()
                .sort_values(by="Est. Cost (₹)", ascending=False)
            )
            show_cost_breakdown_chart(chart_df)
        else:
            st.success("✅ No major nutrient deficiencies detected — standard maintenance doses may suffice.")

        st.markdown("---")
        st.markdown(f"### 🌿 {t('organic_options')}")
        org_data = []
        for o in FERTILISER_PRODUCTS["Organic"]:
            qty = custom_farm_size * 0.4047 * 2000
            cost = qty * o["price_per_kg"]
            org_data.append({
                "Product": o["name"], "NPK (%)": o["npk"],
                "Qty for Farm (kg)": round(qty),
                "Rate (₹/kg)": o["price_per_kg"],
                "Est. Cost (₹)": round(cost)
            })
        st.dataframe(pd.DataFrame(org_data), use_container_width=True, hide_index=True)
        st.caption(f"* {t('organic_caption')}")

# ─────────────────────────────────────────────
# PAGE 3: AI Chatbot
# ─────────────────────────────────────────────
elif page == "chat":
    st.markdown(f"<h1 class='main-title'>🤖 {t('chat_title')}</h1>", unsafe_allow_html=True)
    st.markdown(f"<p class='subtitle'>{t('chat_subtitle')}</p>", unsafe_allow_html=True)

    if st.session_state.report_generated and "soil_report_data" in st.session_state:
        data = st.session_state.soil_report_data
        inputs = st.session_state.soil_inputs
        soil_context = f"""
SOIL INPUTS:
{build_soil_summary(inputs)}

REPORT SUMMARY:
{data['soil_health_report'].get('summary', '')}

KEY CONCERNS:
{chr(10).join(data['soil_health_report'].get('key_concerns', []))}

FERTILISER RECOMMENDATIONS:
{json.dumps(data.get('fertiliser_recommendations', []), ensure_ascii=False, indent=2)}
"""
        st.success(f"✅ {t('report_loaded')}")
    else:
        soil_context = "No soil report available yet. Answer general agricultural questions."
        st.info(f"💡 {t('report_missing_chat')}")

    st.markdown(f"#### 💬 {t('quick_questions')}")
    sugg_cols = st.columns(4)
    suggestions = [
        "Why is my nitrogen low?",
        "How much urea should I apply?",
        "Is rice suitable for my soil?",
        "What should I do before sowing?"
    ]
    for i, sugg in enumerate(suggestions):
        if sugg_cols[i].button(sugg, key=f"sugg_{i}"):
            st.session_state.chat_history.append({"role": "user", "content": sugg})
            with st.spinner("Thinking..."):
                reply = chat_with_advisor(sugg, st.session_state.chat_history[:-1], soil_context, selected_language)
            st.session_state.chat_history.append({"role": "assistant", "content": reply})

    chat_container = st.container()
    with chat_container:
        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                st.markdown(f"<div class='chat-user'>👨‍🌾 {msg['content']}</div>", unsafe_allow_html=True)
            else:
                st.markdown(f"<div class='chat-bot'>🤖 {msg['content']}</div>", unsafe_allow_html=True)

    col1, col2 = st.columns([5, 1])
    with col1:
        user_input = st.text_input(
            "Ask your question...",
            placeholder=t("ask_placeholder"),
            key="chat_input",
            label_visibility="collapsed"
        )
    with col2:
        send_btn = st.button(f"{t('send')} 📨", use_container_width=True, type="primary")

    if send_btn and user_input.strip():
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        with st.spinner("Thinking..."):
            reply = chat_with_advisor(user_input, st.session_state.chat_history[:-1], soil_context, selected_language)
        st.session_state.chat_history.append({"role": "assistant", "content": reply})
        st.rerun()

    if st.button(f"🗑️ {t('clear_chat')}", type="secondary"):
        st.session_state.chat_history = []
        st.rerun()

# ─────────────────────────────────────────────
# PAGE 4: Vocabulary
# ─────────────────────────────────────────────
elif page == "vocab":
    st.markdown(f"<h1 class='main-title'>📖 {t('vocab_title')}</h1>", unsafe_allow_html=True)
    st.markdown(f"<p class='subtitle'>{t('vocab_subtitle')}</p>", unsafe_allow_html=True)

    search_term = st.text_input(f"🔍 {t('search_term')}", placeholder="e.g. pH, urea, NPK")

    lang = LANGUAGES.get(selected_language, "English")
    translate_now = st.button(
        f"🌐 Translate All to {lang}" if lang != "English" else "Showing in English",
        disabled=(lang == "English"),
        type="primary" if lang != "English" else "secondary"
    )

    filtered_vocab = {
        k: v for k, v in VOCABULARY.items()
        if search_term.lower() in k.lower() or search_term.lower() in v["definition"].lower()
    } if search_term else VOCABULARY

    for term, info in filtered_vocab.items():
        display_info = info
        if translate_now and lang != "English":
            with st.spinner(f"Translating {term}..."):
                display_info = translate_vocab({"definition": info["definition"], "ideal_range": info["ideal_range"]}, selected_language)

        with st.expander(f"📘 {term}"):
            col1, col2 = st.columns([3, 1])
            with col1:
                st.markdown(f"**{t('definition')}** {display_info.get('definition', info['definition'])}")
            with col2:
                if info["ideal_range"] != "N/A":
                    st.markdown(
                        f"<div class='range-badge'>✅ {t('ideal')} {display_info.get('ideal_range', info['ideal_range'])}</div>",
                        unsafe_allow_html=True
                    )
