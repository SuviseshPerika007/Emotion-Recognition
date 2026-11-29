"""
app.py
------
The Streamlit front-end for the Emotion Recognition from Speech project.

Pages:
    - Home
    - Prediction
    - Analytics
    - About

Run:
    streamlit run app.py
"""

import os
import io
import json
import time
from datetime import datetime

import numpy as np
import pandas as pd
import librosa
import librosa.display
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from utils import (
    METRICS_PATH, HISTORY_PATH, EMOTIONS, EMOTION_STYLE,
    SAMPLE_RATE, CNN_MODEL_PATH, MLP_MODEL_PATH,
)

# ----------------------------------------------------------------
# PAGE CONFIG
# ----------------------------------------------------------------
st.set_page_config(
    page_title="Speech Emotion Recognition",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------
# CUSTOM CSS — dark mode, gradients, glassmorphism, hover effects
# ----------------------------------------------------------------
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: radial-gradient(circle at 10% 10%, #1b1035 0%, #0f0c29 40%, #0a0a12 100%);
    color: #E5E7EB;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1a1330 0%, #0d0b1a 100%);
    border-right: 1px solid rgba(255,255,255,0.06);
}

.glass-card {
    background: rgba(255, 255, 255, 0.05);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 18px;
    padding: 1.6rem;
    margin-bottom: 1.2rem;
    transition: transform 0.25s ease, box-shadow 0.25s ease;
}
.glass-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 12px 30px rgba(124, 58, 237, 0.25);
}

.hero-title {
    font-size: 2.6rem;
    font-weight: 800;
    background: linear-gradient(90deg, #a78bfa, #f472b6, #60a5fa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.2rem;
}
.hero-sub {
    color: #9CA3AF;
    font-size: 1.05rem;
    margin-bottom: 1.5rem;
}

.metric-pill {
    display: inline-block;
    padding: 0.35rem 0.9rem;
    border-radius: 999px;
    background: rgba(124, 58, 237, 0.18);
    border: 1px solid rgba(167, 139, 250, 0.4);
    color: #C4B5FD;
    font-weight: 600;
    font-size: 0.85rem;
    margin-right: 0.4rem;
}

.emotion-result {
    text-align: center;
    padding: 2rem;
    border-radius: 20px;
    background: linear-gradient(135deg, rgba(167,139,250,0.15), rgba(244,114,182,0.15));
    border: 1px solid rgba(255,255,255,0.12);
    animation: fadeIn 0.6s ease;
}
.emotion-emoji { font-size: 4rem; }
.emotion-name { font-size: 2rem; font-weight: 800; margin-top: 0.3rem; text-transform: capitalize; }

@keyframes fadeIn {
    from { opacity: 0; transform: scale(0.95); }
    to { opacity: 1; transform: scale(1); }
}

.stButton>button {
    border-radius: 12px;
    border: 1px solid rgba(167,139,250,0.5);
    background: linear-gradient(90deg, #7c3aed, #db2777);
    color: white;
    font-weight: 600;
    padding: 0.5rem 1.2rem;
    transition: all 0.2s ease;
}
.stButton>button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 20px rgba(124, 58, 237, 0.4);
}

footer, #MainMenu { visibility: hidden; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ----------------------------------------------------------------
# SESSION STATE
# ----------------------------------------------------------------
if "history" not in st.session_state:
    st.session_state.history = []  # list of dicts: filename, emotion, confidence, timestamp


def load_metrics():
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH) as f:
            return json.load(f)
    return None


def load_training_history():
    if os.path.exists(HISTORY_PATH):
        with open(HISTORY_PATH) as f:
            return json.load(f)
    return None


def models_available() -> bool:
    return os.path.exists(CNN_MODEL_PATH) or os.path.exists(MLP_MODEL_PATH)


# ----------------------------------------------------------------
# SIDEBAR NAVIGATION
# ----------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🎙️ Speech Emotion AI")
    st.caption("Deep learning powered emotion detection")
    page = st.radio(
        "Navigate",
        ["🏠 Home", "🔮 Prediction", "📊 Analytics", "ℹ️ About"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    if models_available():
        st.success("Model loaded ✅")
    else:
        st.warning("No trained model found.\nRun `python train.py` first.")
    st.markdown("---")
    st.caption("Built with TensorFlow, Librosa & Streamlit — 100% free & open-source.")

# ==================================================================
# PAGE: HOME
# ==================================================================
if page == "🏠 Home":
    st.markdown('<div class="hero-title">Speech Emotion Recognition</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-sub">A deep-learning system that detects human emotion '
        'directly from voice recordings using MFCC features and a Convolutional '
        'Neural Network.</div>', unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)
    metrics = load_metrics()
    best_acc = None
    if metrics:
        best = metrics["best_model"]
        best_acc = metrics[best]["accuracy"]

    with col1:
        st.markdown(f"""
        <div class="glass-card">
            <h4>🎯 Model Accuracy</h4>
            <h2>{f"{best_acc*100:.1f}%" if best_acc else "—"}</h2>
            <p style="color:#9CA3AF;">On held-out RAVDESS test set</p>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="glass-card">
            <h4>🎭 Emotions Detected</h4>
            <h2>8</h2>
            <p style="color:#9CA3AF;">Happy, Sad, Angry, Fear, Neutral, Calm, Surprised, Disgust</p>
        </div>""", unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class="glass-card">
            <h4>🧠 Architecture</h4>
            <h2>CNN + MLP</h2>
            <p style="color:#9CA3AF;">Best-performing model auto-selected</p>
        </div>""", unsafe_allow_html=True)

    st.markdown("### How it works")
    steps = [
        ("1️⃣ Upload", "Upload a WAV recording of speech."),
        ("2️⃣ Extract", "MFCC coefficients are extracted from the audio signal."),
        ("3️⃣ Predict", "A trained CNN classifies the MFCC pattern into an emotion."),
        ("4️⃣ Visualize", "Confidence scores, waveform & spectrogram are displayed."),
    ]
    cols = st.columns(4)
    for c, (title, desc) in zip(cols, steps):
        with c:
            st.markdown(f"""
            <div class="glass-card" style="min-height:150px;">
                <h4>{title}</h4>
                <p style="color:#9CA3AF; font-size:0.9rem;">{desc}</p>
            </div>""", unsafe_allow_html=True)

    st.markdown("### Supported Emotions")
    cols = st.columns(4)
    for i, emo in enumerate(EMOTIONS):
        style = EMOTION_STYLE[emo]
        with cols[i % 4]:
            st.markdown(f"""
            <div class="glass-card" style="text-align:center;">
                <div style="font-size:2.2rem;">{style['emoji']}</div>
                <div style="font-weight:700; text-transform:capitalize;">{emo}</div>
            </div>""", unsafe_allow_html=True)

# ==================================================================
# PAGE: PREDICTION
# ==================================================================
elif page == "🔮 Prediction":
    st.markdown('<div class="hero-title">Emotion Prediction</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Upload a WAV file and let the model listen.</div>', unsafe_allow_html=True)

    if not models_available():
        st.error("No trained model found. Please run `python train.py` first (see README).")
        st.stop()

    uploaded_file = st.file_uploader("Drag & drop a WAV audio file", type=["wav"])

    if uploaded_file is not None:
        # Save temp file so librosa / the predictor can read it
        tmp_path = os.path.join("assets", f"_tmp_{uploaded_file.name}")
        with open(tmp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        st.audio(uploaded_file, format="audio/wav")

        col_a, col_b = st.columns(2)

        # ---- Waveform ----
        y_audio, sr = librosa.load(tmp_path, sr=SAMPLE_RATE)
        with col_a:
            st.markdown("**Waveform**")
            fig_wave = go.Figure()
            times = np.linspace(0, len(y_audio) / sr, num=len(y_audio))
            fig_wave.add_trace(go.Scatter(x=times, y=y_audio, line=dict(color="#a78bfa", width=1)))
            fig_wave.update_layout(
                template="plotly_dark", height=280, margin=dict(l=10, r=10, t=10, b=10),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                xaxis_title="Time (s)", yaxis_title="Amplitude",
            )
            st.plotly_chart(fig_wave, use_container_width=True)

        # ---- Mel Spectrogram ----
        with col_b:
            st.markdown("**Mel Spectrogram**")
            mel = librosa.feature.melspectrogram(y=y_audio, sr=sr)
            mel_db = librosa.power_to_db(mel, ref=np.max)
            fig_mel = px.imshow(
                mel_db, aspect="auto", origin="lower", color_continuous_scale="magma",
                labels=dict(x="Time frame", y="Mel band", color="dB"),
            )
            fig_mel.update_layout(
                template="plotly_dark", height=280, margin=dict(l=10, r=10, t=10, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_mel, use_container_width=True)

        # ---- Predict button ----
        if st.button("🔮 Predict Emotion", use_container_width=True):
            progress = st.progress(0, text="Extracting features...")
            for pct in [20, 45, 70]:
                time.sleep(0.15)
                progress.progress(pct, text="Running model inference...")

            from predict import EmotionPredictor
            predictor = EmotionPredictor()
            result = predictor.predict(tmp_path)
            progress.progress(100, text="Done!")
            time.sleep(0.2)
            progress.empty()

            emo = result["emotion"]
            conf = result["confidence"]
            style = EMOTION_STYLE.get(emo, {"emoji": "🎭", "color": "#a78bfa"})

            st.markdown(f"""
            <div class="emotion-result">
                <div class="emotion-emoji">{style['emoji']}</div>
                <div class="emotion-name">{emo}</div>
                <div style="color:#9CA3AF;">Confidence: {conf*100:.1f}% &nbsp;|&nbsp; Model: {result['model_used'].upper()}</div>
            </div>
            """, unsafe_allow_html=True)

            # ---- Confidence gauge ----
            gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=conf * 100,
                title={"text": "Confidence"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": style["color"]},
                    "bgcolor": "rgba(0,0,0,0)",
                },
            ))
            gauge.update_layout(template="plotly_dark", height=250, paper_bgcolor="rgba(0,0,0,0)")

            # ---- Probability bar chart ----
            probs_df = pd.DataFrame({
                "Emotion": list(result["probabilities"].keys()),
                "Probability": [v * 100 for v in result["probabilities"].values()],
            }).sort_values("Probability", ascending=True)
            bar = px.bar(
                probs_df, x="Probability", y="Emotion", orientation="h",
                color="Probability", color_continuous_scale="Purples",
            )
            bar.update_layout(
                template="plotly_dark", height=350, margin=dict(l=10, r=10, t=10, b=10),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            )

            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(gauge, use_container_width=True)
            with c2:
                st.plotly_chart(bar, use_container_width=True)

            # ---- Save to history ----
            st.session_state.history.append({
                "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "File": uploaded_file.name,
                "Emotion": emo,
                "Confidence (%)": round(conf * 100, 2),
                "Model": result["model_used"].upper(),
            })

        os.remove(tmp_path)

    # ---- Prediction history ----
    if st.session_state.history:
        st.markdown("### Prediction History")
        hist_df = pd.DataFrame(st.session_state.history)
        st.dataframe(hist_df, use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            csv_bytes = hist_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download History as CSV", data=csv_bytes,
                file_name="prediction_history.csv", mime="text/csv",
                use_container_width=True,
            )
        with c2:
            if st.button("🗑️ Clear History", use_container_width=True):
                st.session_state.history = []
                st.rerun()

# ==================================================================
# PAGE: ANALYTICS
# ==================================================================
elif page == "📊 Analytics":
    st.markdown('<div class="hero-title">Model Analytics</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Training performance and evaluation metrics.</div>', unsafe_allow_html=True)

    metrics = load_metrics()
    history = load_training_history()

    if not metrics:
        st.info("Train the model with `python train.py` to populate this page.")
        st.stop()

    tab1, tab2, tab3 = st.tabs(["Model Comparison", "Training Curves", "Confusion Matrix"])

    with tab1:
        cnn_acc = metrics["cnn"]["accuracy"] * 100
        mlp_acc = metrics["mlp"]["accuracy"] * 100
        comp_df = pd.DataFrame({
            "Model": ["CNN", "MLP"],
            "Accuracy": [cnn_acc, mlp_acc],
            "F1 Score": [metrics["cnn"]["f1_score"] * 100, metrics["mlp"]["f1_score"] * 100],
        })
        fig = px.bar(comp_df, x="Model", y=["Accuracy", "F1 Score"], barmode="group",
                     color_discrete_sequence=["#a78bfa", "#f472b6"])
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
        st.success(f"Best model: **{metrics['best_model'].upper()}**")

        for name in ["cnn", "mlp"]:
            m = metrics[name]
            st.markdown(f"""
            <div class="glass-card">
                <h4>{name.upper()}</h4>
                <span class="metric-pill">Accuracy: {m['accuracy']*100:.1f}%</span>
                <span class="metric-pill">Precision: {m['precision']*100:.1f}%</span>
                <span class="metric-pill">Recall: {m['recall']*100:.1f}%</span>
                <span class="metric-pill">F1: {m['f1_score']*100:.1f}%</span>
            </div>""", unsafe_allow_html=True)

    with tab2:
        if history:
            hist_df = pd.DataFrame(history)
            hist_df["epoch"] = range(1, len(hist_df) + 1)
            fig1 = px.line(hist_df, x="epoch", y=["accuracy", "val_accuracy"],
                            title="Accuracy", color_discrete_sequence=["#a78bfa", "#f472b6"])
            fig2 = px.line(hist_df, x="epoch", y=["loss", "val_loss"],
                            title="Loss", color_discrete_sequence=["#60a5fa", "#fbbf24"])
            for fig in (fig1, fig2):
                fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            c1, c2 = st.columns(2)
            c1.plotly_chart(fig1, use_container_width=True)
            c2.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("No training history found.")

    with tab3:
        best = metrics["best_model"]
        cm = np.array(metrics[best]["confusion_matrix"])
        fig = px.imshow(
            cm, x=EMOTIONS, y=EMOTIONS, text_auto=True, color_continuous_scale="Purples",
            labels=dict(x="Predicted", y="Actual", color="Count"),
        )
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

# ==================================================================
# PAGE: ABOUT
# ==================================================================
elif page == "ℹ️ About":
    st.markdown('<div class="hero-title">About This Project</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="glass-card">
        <h4>🎯 Purpose</h4>
        <p style="color:#9CA3AF;">An end-to-end machine learning system that classifies human emotion
        from short speech recordings, built entirely with free and open-source tools.</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        <div class="glass-card">
            <h4>🛠️ Tech Stack</h4>
            <span class="metric-pill">Python</span>
            <span class="metric-pill">TensorFlow/Keras</span>
            <span class="metric-pill">Scikit-learn</span>
            <span class="metric-pill">Librosa</span>
            <span class="metric-pill">Streamlit</span>
            <span class="metric-pill">Plotly</span>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="glass-card">
            <h4>📈 Workflow</h4>
            <p style="color:#9CA3AF;">Dataset → Cleaning → MFCC Extraction → Padding → Normalization →
            Train/Test Split → CNN + MLP Training → Evaluation → Best Model Selection → Deployment</p>
        </div>""", unsafe_allow_html=True)

    st.markdown("""
    <div class="glass-card">
        <h4>👤 Author</h4>
        <p style="color:#9CA3AF;">Your Name Here — Machine Learning / Full-Stack Developer</p>
        <p><a href="https://github.com/yourusername" style="color:#a78bfa;">GitHub Profile →</a></p>
    </div>
    """, unsafe_allow_html=True)
