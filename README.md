---
title: RetinaScan AI — Diabetic Retinopathy Detection
emoji: 👁️
colorFrom: blue
colorTo: indigo
sdk: streamlit
sdk_version: 1.45.0
app_file: app.py
pinned: true
license: mit
short_description: EfficientNetB3-powered 3-class diabetic retinopathy grader
---

# 👁️ RetinaScan AI — Diabetic Retinopathy Detection

An AI-powered fundus image analyser built using **EfficientNetB3** (TensorFlow/Keras) that grades diabetic retinopathy into 3 severity levels in real time.

## 🧠 Model Architecture

| Component | Details |
|-----------|---------|
| **Backbone** | EfficientNetB3 (ImageNet pretrained) |
| **Input Size** | 300 × 300 × 3 |
| **Head** | GAP → BN → Dense(512) → Dropout → BN → Dense(256) → Dropout → Softmax(3) |
| **Output Classes** | No DR · Mild NPDR · Moderate NPDR |
| **Framework** | TensorFlow 2.x / Keras |

## 📊 Classes

| Class | Label | Clinical Action |
|-------|-------|----------------|
| 0 | No Diabetic Retinopathy | Routine annual exam |
| 1 | Mild Non-Proliferative DR | Follow-up within 12 months |
| 2 | Moderate Non-Proliferative DR | Ophthalmology referral in 3–6 months |

## 🚀 How to Use

1. Upload a **fundus retinal image** (JPG / PNG / WEBP)
2. Click **Analyse Retinal Image**
3. Get instant prediction with confidence scores and clinical urgency rating

## ⚠️ Disclaimer

This tool is for **educational and research purposes only**. It is not a substitute for professional ophthalmological examination or clinical diagnosis.

## 🛠️ Built By

**DataMites AI Engineering Capstone — PR-0019**  
Built with TensorFlow · Streamlit · EfficientNetB3

---

*Connect on [LinkedIn](https://linkedin.com) | [GitHub](https://github.com)*
