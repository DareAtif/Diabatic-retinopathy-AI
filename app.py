import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from tensorflow.keras.applications.efficientnet import preprocess_input
import io
import os
import time
import base64

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="RetinaScan AI",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────
#  CUSTOM CSS — Dark Clinical Theme
# ─────────────────────────────────────────────
st.markdown("""
<style>
  /* ── Imports ── */
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Space+Grotesk:wght@400;600;700&display=swap');

  /* ── Global Reset ── */
  html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
  }
  .stApp {
    background: #0A0E1A;
    color: #E2E8F0;
  }

  /* ── Hide default streamlit elements ── */
  #MainMenu, footer, header {visibility: hidden;}
  .block-container {padding-top: 1rem; padding-bottom: 2rem; max-width: 1100px;}

  /* ── HERO HEADER ── */
  .hero-wrap {
    text-align: center;
    padding: 2.5rem 1rem 1.5rem;
    background: linear-gradient(135deg, #0D1B3E 0%, #0A0E1A 60%);
    border-bottom: 1px solid rgba(59,130,246,0.2);
    margin-bottom: 2rem;
    border-radius: 0 0 1.5rem 1.5rem;
  }
  .hero-badge {
    display: inline-block;
    background: rgba(59,130,246,0.15);
    border: 1px solid rgba(59,130,246,0.4);
    color: #60A5FA;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    padding: 0.35rem 0.9rem;
    border-radius: 100px;
    margin-bottom: 1rem;
  }
  .hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: clamp(2rem, 5vw, 3.2rem);
    font-weight: 700;
    letter-spacing: -0.02em;
    line-height: 1.1;
    color: #F1F5F9;
    margin: 0 0 0.6rem;
  }
  .hero-title span {
    background: linear-gradient(135deg, #3B82F6, #06B6D4);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
  }
  .hero-sub {
    color: #94A3B8;
    font-size: 1.05rem;
    font-weight: 400;
    max-width: 560px;
    margin: 0 auto;
    line-height: 1.6;
  }
  .hero-tags {
    display: flex;
    justify-content: center;
    gap: 0.5rem;
    flex-wrap: wrap;
    margin-top: 1.2rem;
  }
  .hero-tag {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 100px;
    padding: 0.3rem 0.75rem;
    font-size: 0.75rem;
    color: #CBD5E1;
  }

  /* ── CARDS ── */
  .card {
    background: #111827;
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 1rem;
    padding: 1.5rem;
    margin-bottom: 1rem;
  }
  .card-header {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 0.8rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #60A5FA;
    margin-bottom: 1rem;
  }

  /* ── UPLOAD ZONE ── */
  .upload-zone {
    border: 2px dashed rgba(59,130,246,0.35);
    border-radius: 1rem;
    padding: 2.5rem 1.5rem;
    text-align: center;
    background: rgba(59,130,246,0.04);
    transition: border-color 0.2s;
  }
  .upload-icon { font-size: 2.5rem; margin-bottom: 0.5rem; }
  .upload-text { color: #94A3B8; font-size: 0.9rem; }
  [data-testid="stFileUploader"] > div {
    border: none !important;
    background: transparent !important;
  }
  [data-testid="stFileUploader"] label {display: none;}

  /* ── RESULT CARD ── */
  .result-card {
    border-radius: 1rem;
    padding: 1.8rem;
    text-align: center;
    margin-top: 1rem;
    position: relative;
    overflow: hidden;
  }
  .result-card.no-dr {
    background: linear-gradient(135deg, rgba(16,185,129,0.12), rgba(6,78,59,0.1));
    border: 1px solid rgba(16,185,129,0.35);
  }
  .result-card.mild-dr {
    background: linear-gradient(135deg, rgba(245,158,11,0.12), rgba(92,59,6,0.1));
    border: 1px solid rgba(245,158,11,0.35);
  }
  .result-card.moderate-dr {
    background: linear-gradient(135deg, rgba(239,68,68,0.12), rgba(127,29,29,0.1));
    border: 1px solid rgba(239,68,68,0.35);
  }
  .result-label {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.6rem;
    font-weight: 700;
    margin: 0.5rem 0 0.3rem;
  }
  .result-icon { font-size: 2.8rem; }
  .result-conf { font-size: 0.85rem; color: #94A3B8; margin-top: 0.2rem; }
  .result-desc { font-size: 0.9rem; line-height: 1.6; margin-top: 1rem; color: #CBD5E1; }

  /* ── PROBABILITY BARS ── */
  .prob-row {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    margin-bottom: 0.6rem;
  }
  .prob-label {
    width: 160px;
    font-size: 0.82rem;
    color: #94A3B8;
    flex-shrink: 0;
  }
  .prob-track {
    flex: 1;
    height: 8px;
    background: rgba(255,255,255,0.06);
    border-radius: 100px;
    overflow: hidden;
  }
  .prob-fill {
    height: 100%;
    border-radius: 100px;
    transition: width 0.6s ease;
  }
  .prob-val {
    width: 45px;
    text-align: right;
    font-size: 0.82rem;
    font-weight: 600;
    color: #E2E8F0;
  }

  /* ── INFO PILLS ── */
  .info-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 0.75rem;
    margin-top: 0.5rem;
  }
  .info-pill {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 0.75rem;
    padding: 0.85rem 0.75rem;
    text-align: center;
  }
  .info-pill-val {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.1rem;
    font-weight: 700;
    color: #60A5FA;
  }
  .info-pill-key {
    font-size: 0.7rem;
    color: #64748B;
    margin-top: 0.2rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
  }

  /* ── DISCLAIMER ── */
  .disclaimer {
    background: rgba(245,158,11,0.07);
    border: 1px solid rgba(245,158,11,0.2);
    border-radius: 0.75rem;
    padding: 0.85rem 1rem;
    font-size: 0.78rem;
    color: #FCD34D;
    line-height: 1.5;
    margin-top: 1.5rem;
  }

  /* ── SIDEBAR OVERRIDE ── */
  [data-testid="stSidebar"] {background: #0D1117 !important;}

  /* ── SPINNER ── */
  .stSpinner > div {border-top-color: #3B82F6 !important;}

  /* ── FOOTER ── */
  .app-footer {
    text-align: center;
    padding: 2rem 0 1rem;
    color: #374151;
    font-size: 0.78rem;
    border-top: 1px solid rgba(255,255,255,0.05);
    margin-top: 2rem;
  }
  .app-footer a {color: #3B82F6; text-decoration: none;}

  /* ── Streamlit button tweak ── */
  .stButton > button {
    background: linear-gradient(135deg, #2563EB, #0EA5E9);
    color: white;
    border: none;
    border-radius: 0.6rem;
    padding: 0.5rem 1.5rem;
    font-weight: 600;
    font-size: 0.9rem;
    transition: opacity 0.2s;
  }
  .stButton > button:hover {opacity: 0.88;}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  MODEL LOADER
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model():
    model_path = "best_final.keras"
    if not os.path.exists(model_path):
        model_path = "/mnt/user-data/uploads/best_final.keras"
    return tf.keras.models.load_model(model_path)


# ─────────────────────────────────────────────
#  CLASS CONFIG
# ─────────────────────────────────────────────
CLASSES = {
    # class_index 0 → label 0 → cat 1 → "Mild / No DR"
    0: {
        "name": "Mild / No DR",
        "full": "Mild or No Diabetic Retinopathy",
        "css": "no-dr",
        "icon": "✅",
        "color": "#10B981",
        "bar_color": "#10B981",
        "desc": "No significant retinopathy detected. Continue routine annual eye examinations and maintain good blood sugar control.",
        "urgency": "Routine",
    },
    # class_index 1 → label 1 → cat 2 → "Moderate DR"
    1: {
        "name": "Moderate DR",
        "full": "Moderate Diabetic Retinopathy",
        "css": "mild-dr",
        "icon": "⚠️",
        "color": "#F59E0B",
        "bar_color": "#F59E0B",
        "desc": "Moderate diabetic retinopathy detected. Multiple retinal changes observed. Ophthalmology follow-up recommended within 3-6 months.",
        "urgency": "Monitor",
    },
    # class_index 2 → label 2 → cat 3 → "Severe DR"
    2: {
        "name": "Severe DR",
        "full": "Severe / Proliferative Diabetic Retinopathy",
        "css": "moderate-dr",
        "icon": "🔴",
        "color": "#EF4444",
        "bar_color": "#EF4444",
        "desc": "Severe or proliferative retinopathy detected. Significant risk of vision loss. Urgent ophthalmology referral required — do not delay.",
        "urgency": "Urgent Referral",
    },
}


# ─────────────────────────────────────────────
#  PREPROCESSING
# ─────────────────────────────────────────────
def preprocess_image(img: Image.Image) -> np.ndarray:
    img = img.convert("RGB").resize((300, 300), Image.LANCZOS)
    arr = np.array(img, dtype=np.float32)          # keep 0–255 range
    arr = preprocess_input(arr)                     # EfficientNet-specific scaling
    return np.expand_dims(arr, axis=0)


# ─────────────────────────────────────────────
#  PROBABILITY BARS HTML
# ─────────────────────────────────────────────
def render_prob_bars(probs: np.ndarray) -> str:
    html = ""
    for i, p in enumerate(probs):
        pct = p * 100
        color = CLASSES[i]["bar_color"]
        html += f"""
        <div class="prob-row">
          <div class="prob-label">{CLASSES[i]['name']}</div>
          <div class="prob-track">
            <div class="prob-fill" style="width:{pct:.1f}%; background:{color};"></div>
          </div>
          <div class="prob-val">{pct:.1f}%</div>
        </div>"""
    return html


# ─────────────────────────────────────────────
#  HERO
# ─────────────────────────────────────────────
st.markdown("""
<div class="hero-wrap">
  <div class="hero-badge">🔬 AI-Powered Clinical Tool</div>
  <h1 class="hero-title">RetinaScan <span>AI</span></h1>
  <p class="hero-sub">Diabetic Retinopathy Detection using deep learning. Upload a fundus image for instant grading powered by EfficientNetB3.</p>
  <div class="hero-tags">
    <span class="hero-tag">EfficientNetB3</span>
    <span class="hero-tag">300 × 300 Input</span>
    <span class="hero-tag">3-Class Grading</span>
    <span class="hero-tag">Real-Time Inference</span>
  </div>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  LOAD MODEL (with status)
# ─────────────────────────────────────────────
with st.spinner("Loading EfficientNetB3 model…"):
    try:
        model = load_model()
        model_loaded = True
    except Exception as e:
        model_loaded = False
        st.error(f"Model load failed: {e}")

if model_loaded:
    st.markdown(
        '<div style="text-align:center; color:#10B981; font-size:0.8rem; margin-bottom:1.5rem;">● Model loaded successfully</div>',
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────
#  TWO-COLUMN LAYOUT
# ─────────────────────────────────────────────
col_left, col_right = st.columns([1, 1], gap="large")

with col_left:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="card-header">📂 Upload Fundus Image</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="upload-zone">
      <div class="upload-icon">🖼️</div>
      <div class="upload-text">Drop a fundus retinal image here<br>JPG · PNG · JPEG · WEBP</div>
    </div>
    """, unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "Upload fundus image",
        type=["jpg", "jpeg", "png", "webp"],
        label_visibility="collapsed",
    )

    if uploaded:
        img = Image.open(uploaded)
        st.image(img, caption="Uploaded fundus image", use_container_width=True)

        # Quick stats
        st.markdown(f"""
        <div class="info-grid">
          <div class="info-pill">
            <div class="info-pill-val">{img.size[0]}×{img.size[1]}</div>
            <div class="info-pill-key">Resolution</div>
          </div>
          <div class="info-pill">
            <div class="info-pill-val">{img.mode}</div>
            <div class="info-pill-key">Color Mode</div>
          </div>
          <div class="info-pill">
            <div class="info-pill-val">{round(uploaded.size/1024, 1)} KB</div>
            <div class="info-pill-key">File Size</div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

    # How it works
    st.markdown("""
    <div class="card">
      <div class="card-header">⚙️ How It Works</div>
      <div style="color:#94A3B8; font-size:0.85rem; line-height:1.9;">
        <b style="color:#CBD5E1;">1. Preprocess</b> — Image resized to 300×300, normalised to [0,1]<br>
        <b style="color:#CBD5E1;">2. EfficientNetB3</b> — Deep feature extraction via ImageNet-pretrained backbone<br>
        <b style="color:#CBD5E1;">3. Custom Head</b> — GAP → BN → Dense(512) → Dense(256) → Softmax(3)<br>
        <b style="color:#CBD5E1;">4. Grade</b> — Probability distribution across 3 severity classes
      </div>
    </div>
    """, unsafe_allow_html=True)


with col_right:
    if uploaded and model_loaded:
        if st.button("🔍  Analyse Retinal Image", use_container_width=True):
            with st.spinner("Running inference…"):
                t0 = time.time()
                arr = preprocess_image(img)
                preds = model.predict(arr, verbose=0)[0]
                elapsed = (time.time() - t0) * 1000
                top_cls = int(np.argmax(preds))
                top_conf = float(preds[top_cls])
                info = CLASSES[top_cls]

            # Result card
            st.markdown(f"""
            <div class="result-card {info['css']}">
              <div class="result-icon">{info['icon']}</div>
              <div class="result-label" style="color:{info['color']};">{info['full']}</div>
              <div class="result-conf">Confidence: {top_conf*100:.1f}% &nbsp;·&nbsp; Inference: {elapsed:.0f} ms</div>
              <div class="result-desc">{info['desc']}</div>
            </div>
            """, unsafe_allow_html=True)

            # Probability breakdown
            st.markdown('<div class="card" style="margin-top:1rem;">', unsafe_allow_html=True)
            st.markdown('<div class="card-header">📊 Class Probability Breakdown</div>', unsafe_allow_html=True)
            st.markdown(render_prob_bars(preds), unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

            # Clinical urgency chip
            urgency_color = {"Routine": "#10B981", "Monitor": "#F59E0B", "Referral": "#EF4444", "Urgent Referral": "#EF4444"}[info["urgency"]]
            st.markdown(f"""
            <div style="display:flex; align-items:center; gap:0.5rem; margin-top:0.5rem;">
              <span style="font-size:0.78rem; color:#64748B;">Clinical urgency:</span>
              <span style="background:{urgency_color}22; border:1px solid {urgency_color}66;
                           color:{urgency_color}; border-radius:100px; padding:0.2rem 0.7rem;
                           font-size:0.75rem; font-weight:600;">{info['urgency']}</span>
            </div>
            """, unsafe_allow_html=True)

    elif not uploaded:
        st.markdown("""
        <div class="card" style="text-align:center; padding:3rem 1.5rem;">
          <div style="font-size:3rem; margin-bottom:1rem;">👁️</div>
          <div style="color:#475569; font-size:0.95rem; line-height:1.7;">
            Upload a fundus image on the left<br>to begin the analysis.
          </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="card" style="text-align:center; padding:2rem 1.5rem;">
          <div style="color:#475569; font-size:0.9rem;">
            Model not loaded. Please check the .keras file path.
          </div>
        </div>
        """, unsafe_allow_html=True)

    # Disclaimer
    st.markdown("""
    <div class="disclaimer">
      ⚠️ <b>Medical Disclaimer:</b> This tool is intended for educational and research purposes only.
      It is not a substitute for professional ophthalmological examination or clinical diagnosis.
      Always consult a qualified healthcare professional for medical decisions.
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  FOOTER
# ─────────────────────────────────────────────
st.markdown("""
<div class="app-footer">
  Built with <b>EfficientNetB3 + TensorFlow + Streamlit</b> &nbsp;·&nbsp;
  DataMites AI Engineering Capstone PR-0019 &nbsp;·&nbsp;
  <a href="https://github.com" target="_blank">GitHub</a>
</div>
""", unsafe_allow_html=True)
