# 🚀 Deployment Guide — RetinaScan AI on Hugging Face Spaces

## Files Checklist

Your Hugging Face Space folder should contain exactly these files:

```
retinopathy_app/
├── app.py               ✅  Main Streamlit application
├── best_final.keras     ✅  Your trained EfficientNetB3 model
├── requirements.txt     ✅  Python dependencies
└── README.md            ✅  Space description (with YAML frontmatter)
```

---

## Step 1 — Create a Hugging Face Account

Go to https://huggingface.co and create a free account.

---

## Step 2 — Create a New Space

1. Click your profile → **New Space**
2. Fill in:
   - **Space name**: `retinascan-ai` (or anything you like)
   - **License**: MIT
   - **SDK**: Streamlit ← (important!)
   - **Hardware**: CPU Basic (free tier is fine)
3. Click **Create Space**

---

## Step 3 — Upload Files

### Option A — Via Web UI (Easiest)
1. Inside your Space, click **Files** tab
2. Click **Add file → Upload files**
3. Upload: `app.py`, `requirements.txt`, `README.md`, `best_final.keras`
4. Commit the changes

> ⚠️ Note: `best_final.keras` is ~94 MB.
> Hugging Face supports files up to 10 GB via Git LFS.
> Large files are automatically handled by HF's web uploader.

### Option B — Via Git (Recommended for large model)

```bash
# Install git-lfs first
git lfs install

# Clone your space repo
git clone https://huggingface.co/spaces/YOUR_USERNAME/retinascan-ai
cd retinascan-ai

# Copy your files here
cp /path/to/app.py .
cp /path/to/requirements.txt .
cp /path/to/README.md .
cp /path/to/best_final.keras .

# Track large file
git lfs track "*.keras"
git add .gitattributes
git add .
git commit -m "Initial deployment: RetinaScan AI"
git push
```

---

## Step 4 — Wait for Build

After pushing, Hugging Face will:
1. Install requirements from `requirements.txt`
2. Launch the Streamlit app
3. Show **Running** status (takes ~3–5 min first time)

Your live URL will be:
`https://huggingface.co/spaces/YOUR_USERNAME/retinascan-ai`

---

## Step 5 — Test It

1. Open the Space URL
2. Upload a fundus image (use a sample from Kaggle APTOS/EyePACS dataset)
3. Click **Analyse Retinal Image**
4. Verify results look correct

---

## Step 6 — Share on LinkedIn 🎯

Post template:

```
🔬 Excited to share my DataMites AI Engineering Capstone Project!

I built RetinaScan AI — a Diabetic Retinopathy Detection tool powered by EfficientNetB3.

🔹 3-class grading: No DR → Mild NPDR → Moderate NPDR
🔹 EfficientNetB3 backbone (300×300 input)
🔹 Real-time fundus image analysis
🔹 Deployed live on Hugging Face Spaces

💡 What I built:
• Two-phase training strategy
• Custom classification head
• Grad-CAM explainability
• Streamlit web app deployment

🔗 Try it live: [your HF link]
🔗 GitHub: [your repo link]

#DataScience #DeepLearning #ComputerVision #MedicalAI
#EfficientNet #TensorFlow #StreamlitApp #HuggingFace
#DiabetesAwareness #AIinHealthcare #DataMites
```

---

## Local Testing

Before uploading, test locally:

```bash
pip install streamlit tensorflow pillow
cd retinopathy_app
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| Model not found | Make sure `best_final.keras` is in root of Space, not in subfolder |
| Build timeout | TF install takes time; free tier has 5-min build limit. Use smaller TF if needed |
| OOM error | CPU Basic has 16 GB RAM; TF model is ~94MB so should be fine |
| Slow inference | First prediction is slow (model warmup); subsequent ones are faster |
