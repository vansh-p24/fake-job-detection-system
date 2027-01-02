import streamlit as st
import joblib
import numpy as np
import os
import re
import hashlib
from pathlib import Path
import requests
from scipy.sparse import hstack, csr_matrix
from utils import clean_text, extract_scam_features

MODEL_DIR = Path(__file__).resolve().parent / 'model'
STT_URL = os.getenv("STT_URL", "")
STT_KEY = os.getenv("STT_API_KEY", "")
STT_ORIGIN = os.getenv("STT_ORIGIN", "http://3.110.168.231:8501")

# -----------------------------------
# Page Config
# -----------------------------------
st.set_page_config(
    page_title="Fake Job Detector",
    page_icon="🔍",
    layout="centered"
)

# -----------------------------------
# Custom CSS for Premium Look
# -----------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    * { font-family: 'Inter', sans-serif; }

    .main { background: linear-gradient(135deg, #0f0c29, #302b63, #24243e); }

    .stApp {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    }

    .header-title {
        text-align: center;
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(90deg, #00d2ff, #7b2ff7);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }

    .header-sub {
        text-align: center;
        color: #a0a0b8;
        font-size: 1.1rem;
        margin-top: 0;
        margin-bottom: 2rem;
    }

    .result-card {
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 16px;
        padding: 2rem;
        margin: 1.5rem 0;
        backdrop-filter: blur(10px);
    }

    .prob-number {
        font-size: 4rem;
        font-weight: 800;
        text-align: center;
        margin: 0.5rem 0;
    }

    .prob-label {
        text-align: center;
        font-size: 1.1rem;
        color: #a0a0b8;
    }

    .risk-high {
        color: #ff4b4b;
        background: rgba(255,75,75,0.1);
        border: 1px solid rgba(255,75,75,0.3);
        border-radius: 12px;
        padding: 1rem 1.5rem;
        text-align: center;
        font-weight: 600;
        font-size: 1.2rem;
    }

    .risk-medium {
        color: #ffa726;
        background: rgba(255,167,38,0.1);
        border: 1px solid rgba(255,167,38,0.3);
        border-radius: 12px;
        padding: 1rem 1.5rem;
        text-align: center;
        font-weight: 600;
        font-size: 1.2rem;
    }

    .risk-low {
        color: #66bb6a;
        background: rgba(102,187,106,0.1);
        border: 1px solid rgba(102,187,106,0.3);
        border-radius: 12px;
        padding: 1rem 1.5rem;
        text-align: center;
        font-weight: 600;
        font-size: 1.2rem;
    }

    .flag-item {
        background: rgba(255,75,75,0.08);
        border-left: 3px solid #ff4b4b;
        padding: 0.5rem 1rem;
        margin: 0.4rem 0;
        border-radius: 0 8px 8px 0;
        color: #e0e0e0;
        font-size: 0.95rem;
    }

    .stats-row {
        display: flex;
        justify-content: space-around;
        margin: 1rem 0;
    }

    .stat-box {
        text-align: center;
        padding: 1rem;
    }

    .stat-number {
        font-size: 1.8rem;
        font-weight: 700;
        color: #00d2ff;
    }

    .stat-label {
        font-size: 0.8rem;
        color: #a0a0b8;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    .stTextArea textarea {
        background: rgba(255,255,255,0.05) !important;
        border: 1px solid rgba(255,255,255,0.15) !important;
        border-radius: 12px !important;
        color: #e0e0e0 !important;
        font-size: 0.95rem !important;
        min-height: 200px !important;
    }

    .stTextArea textarea:focus {
        border-color: #7b2ff7 !important;
        box-shadow: 0 0 0 2px rgba(123,47,247,0.2) !important;
    }

    .stButton > button {
        width: 100%;
        background: linear-gradient(90deg, #7b2ff7, #00d2ff) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.75rem 2rem !important;
        font-size: 1.1rem !important;
        font-weight: 600 !important;
        transition: all 0.3s ease !important;
    }

    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 25px rgba(123,47,247,0.4) !important;
    }

    .footer-text {
        text-align: center;
        color: #666;
        font-size: 0.8rem;
        margin-top: 3rem;
        padding-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)


# -----------------------------------
# Load Model
# -----------------------------------
@st.cache_resource
def load_model():
    m = joblib.load(MODEL_DIR / 'model.pkl')
    v = joblib.load(MODEL_DIR / 'vectorizer.pkl')
    t = joblib.load(MODEL_DIR / 'threshold.pkl')
    return m, v, t

model, vectorizer, threshold = load_model()


# -----------------------------------
# Header
# -----------------------------------
st.markdown('<h1 class="header-title">Fake Job Detector</h1>', unsafe_allow_html=True)
st.markdown('<p class="header-sub">AI-powered scam detection using XGBoost + NLP</p>', unsafe_allow_html=True)

# Stats bar
st.markdown("""
<div class="result-card">
    <div class="stats-row">
        <div class="stat-box">
            <div class="stat-number">22K+</div>
            <div class="stat-label">Jobs Trained On</div>
        </div>
        <div class="stat-box">
            <div class="stat-number">98%</div>
            <div class="stat-label">Accuracy</div>
        </div>
        <div class="stat-box">
            <div class="stat-number">25</div>
            <div class="stat-label">Scam Patterns</div>
        </div>
        <div class="stat-box">
            <div class="stat-number">7K+</div>
            <div class="stat-label">Text Features</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# -----------------------------------
# Optional Voice-to-Text Input
# -----------------------------------
if "job_description" not in st.session_state:
    st.session_state["job_description"] = ""
if "last_audio_sig" not in st.session_state:
    st.session_state["last_audio_sig"] = None

with st.expander("🎙️ Voice / Audio Input (optional) — transcribe a job posting", expanded=False):
    if not STT_URL or not STT_KEY:
        st.info("Voice-to-text API is not configured on this server. Paste a job description below.")
    else:
        lang_choice = st.selectbox(
            "Spoken language",
            options=[("Auto-detect", ""), ("English", "en"), ("Hindi", "hi"), ("Gujarati", "gu")],
            format_func=lambda x: x[0],
            key="stt_language",
        )
        col_mic, col_file = st.columns(2)
        with col_mic:
            recorded_audio = st.audio_input("Record via microphone (requires HTTPS/localhost)")
        with col_file:
            uploaded_audio = st.file_uploader(
                "Or upload audio file",
                type=["wav", "mp3", "m4a", "ogg", "webm"],
                help="Works over plain HTTP as well as HTTPS.",
            )

        audio_obj = recorded_audio or uploaded_audio
        if audio_obj is not None:
            audio_bytes = audio_obj.getvalue()
            audio_sig = f"{hashlib.sha256(audio_bytes).hexdigest()}:{lang_choice[1]}"
            if st.session_state["last_audio_sig"] != audio_sig:
                filename = getattr(audio_obj, "name", None) or "recording.wav"
                mime_type = getattr(audio_obj, "type", None) or "audio/wav"
                with st.spinner("Transcribing audio..."):
                    try:
                        res = requests.post(
                            STT_URL,
                            headers={
                                "Authorization": f"Bearer {STT_KEY}",
                                "Origin": STT_ORIGIN,
                            },
                            files={"file": (filename, audio_bytes, mime_type)},
                            data={"language": lang_choice[1], "engine": "auto"},
                            timeout=120,
                        )
                        if res.ok:
                            transcript = res.json().get("text", "").strip()
                            st.session_state["last_audio_sig"] = audio_sig
                            if transcript:
                                st.session_state["job_description"] = transcript
                                st.success("Transcribed! Review the text below and click Analyze Job Posting.")
                            else:
                                st.warning("Audio was processed, but no speech text was returned.")
                        else:
                            st.error(f"Transcription error ({res.status_code}): {res.text[:300]}")
                    except requests.RequestException as exc:
                        st.error(f"Could not reach voice-to-text API: {exc}")

# -----------------------------------
# Input
# -----------------------------------
st.markdown("")
user_input = st.text_area(
    "Paste a job description below to analyze",
    height=200,
    key="job_description",
    placeholder="Paste the full job posting here — title, description, requirements, benefits..."
)

analyze = st.button("Analyze Job Posting")

# -----------------------------------
# Prediction
# -----------------------------------
if analyze:
    if user_input.strip() == "":
        st.warning("Please paste a job description first.")
    else:
        with st.spinner("Analyzing job posting..."):
            # Build features exactly like training
            cleaned = clean_text(user_input)
            tfidf_vec = vectorizer.transform([cleaned])
            scam_vec = csr_matrix(extract_scam_features(user_input).reshape(1, -1))
            combined = hstack([tfidf_vec, scam_vec])

            # Predict
            prob_fake = float(model.predict_proba(combined)[0][1])
            percent = prob_fake * 100
            is_fake = prob_fake >= threshold

        # --- Result Card ---
        if percent >= 60:
            color = "#ff4b4b"
            risk_class = "risk-high"
            risk_text = "HIGH RISK — This job posting looks like a scam"
        elif percent >= 35:
            color = "#ffa726"
            risk_class = "risk-medium"
            risk_text = "MEDIUM RISK — Proceed with caution"
        else:
            color = "#66bb6a"
            risk_class = "risk-low"
            risk_text = "LOW RISK — This job appears legitimate"

        st.markdown(f"""
        <div class="result-card">
            <p class="prob-label">Fraud Probability</p>
            <p class="prob-number" style="color: {color};">{percent:.1f}%</p>
            <div class="{risk_class}">{risk_text}</div>
        </div>
        """, unsafe_allow_html=True)

        # --- Progress Bar ---
        st.progress(min(prob_fake, 1.0))

        # --- Red Flags ---
        flags = []
        flag_labels = {
            r'work\s*from\s*home': "Work from home emphasis",
            r'no\s*(prior\s*)?experience\s*(required|needed)': "No experience required",
            r'freshers?\s*(can\s*apply|welcome|encouraged)': "Freshers can apply",
            r'guaranteed\s*(weekly|daily|monthly)?\s*pay': "Guaranteed payments",
            r'immediate\s*(hiring|start|joining)': "Immediate hiring / urgent",
            r'urgently\s*hiring': "Urgently hiring",
            r'earn\s*(up\s*to|from|money)': "Earn money promise",
            r'telegram|whatsapp': "Communication via Telegram/WhatsApp",
            r'no\s*fixed\s*(working\s*)?hours': "No fixed working hours",
            r'work\s*from\s*anywhere': "Work from anywhere",
            r'performance[\s\-]*based\s*bonus': "Performance-based bonus claim",
            r'weekly\s*pay(ment|out)?s?': "Weekly payments",
            r'training\s*will\s*be\s*(given|provided)': "Training will be provided",
            r'must\s*have\s*a?\s*laptop': "Must have laptop (basic setup)",
            r'start\s*immediately': "Start immediately",
            r'simple\s*(data|task|work)': "Simple/easy tasks",
            r'high\s*earning\s*potential': "High earning potential claim",
            r'no\s*interview': "No interview required",
            r'limited\s*(seats?|positions?|slots?)': "Limited positions (pressure tactic)",
            r'join\s*(our\s*)?(telegram|whatsapp)': "Join Telegram/WhatsApp group",
            r'send\s*(your\s*)?(resume|cv)\s*(to|on|via)\s*(whatsapp|telegram|email)': "Send resume via WhatsApp/Telegram",
            r'contact\s*(hr|us)\s*(on|via)\s*(whatsapp|telegram)': "Contact HR on WhatsApp/Telegram",
            r'pay\s*(registration|fee|advance)': "Pay registration/advance fee",
            r'100%\s*(remote|guaranteed)': "100% guaranteed claims",
            r'data\s*entry\s*(operator|clerk|job)': "Data entry job (common scam)",
        }

        for pattern, label in flag_labels.items():
            if re.search(pattern, user_input.lower()):
                flags.append(label)

        if flags:
            st.markdown("### 🚩 Red Flags Detected")
            for flag in flags:
                st.markdown(f'<div class="flag-item">⚠ {flag}</div>', unsafe_allow_html=True)
        else:
            st.markdown("### ✅ No Common Scam Patterns Detected")
            st.markdown("No known red flags found in this posting.")

        # --- Threshold Info ---
        st.markdown("")
        st.caption(f"Model threshold: {threshold:.3f} | Confidence: {abs(prob_fake - 0.5)*200:.0f}%")

# -----------------------------------
# Footer
# -----------------------------------
st.markdown('<p class="footer-text">Powered by XGBoost + TF-IDF + Scam Pattern Detection | Trained on 22,000+ job postings</p>', unsafe_allow_html=True)