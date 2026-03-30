# 🔮 SentimentScope — Social Media Sentiment Analysis

A production-ready ML pipeline and premium Streamlit dashboard for analysing sentiment in social-media text.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-red?logo=streamlit)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange?logo=scikit-learn)

---

## ✨ Features

| Feature | Details |
|---------|---------|
| **ML Pipeline** | Naive Bayes, Logistic Regression, LinearSVC (SVM) |
| **Text Preprocessing** | Lowercase, URL/mention/hashtag removal, stopwords, lemmatisation |
| **Feature Extraction** | TF-IDF with 1-3 n-grams, sublinear TF, 15 000 features |
| **Evaluation** | Accuracy, Precision, Recall, F1 Score per model |
| **Visualisations** | Sentiment distribution, model comparison, confusion matrices, word frequency |
| **Web UI** | Premium SaaS dashboard with structured CSS styling, custom dark theme, and animated badges |
| **Batch Prediction** | Analyse multiple texts at once with per-row sentiment badges |
| **Reproducibility** | Seed = 42, models saved as `.pkl` |

---

## 📁 File Structure

```
sentiment_analysis/
├── sentiment_analysis.py   # Core ML pipeline
├── app.py                  # Streamlit web app (main dashboard logic)
├── ui_factory.py           # Streamlit premium UI widgets & custom HTML components
├── style.css               # Dark theme global CSS for perfect alignment
├── requirements.txt        # All dependencies
├── README.md               # This file
├── .streamlit/             # Streamlit configuration overrides (e.g. config.toml)
├── models/                 # (generated) Trained .pkl files
└── plots/                  # (generated) Saved chart images
```

---

## 🚀 Quick Start

### 1. Clone the repo

```bash
git clone https://github.com/YEGNESWAR07/social_media_sentiment_analysis.git
cd social_media_sentiment_analysis/sentiment_analysis
```

### 2. Create a virtual environment (optional but recommended)

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the CLI pipeline

```bash
python sentiment_analysis.py
```

This will:
- Load the Twitter dataset (required: twitter.csv)
- Preprocess text, train 3 models, and evaluate them
- Save models to `models/` and charts to `plots/`

### 5. Launch the Streamlit dashboard

```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---



## 📊 Dashboard Tabs

1. **Predict** — Single and batch text analysis with animated sentiment badges
2. **Performance** — Metric cards, model comparison chart, confusion matrices
3. **Insights** — Distribution charts, word frequency analysis, classification reports

---

## 🛠️ Tech Stack

- **Python 3.10+**
- **scikit-learn** — ML models & metrics
- **NLTK** — Text tokenisation & lemmatisation
- **matplotlib** — Dark-themed charts
- **Streamlit** — Interactive web dashboard
- **pandas / numpy** — Data manipulation

---

## 📝 Notes

- NLTK data packages (`stopwords`, `wordnet`, `punkt`, `omw-1.4`) are downloaded automatically on first run.
- Place a `twitter.csv` file in the project root or one level up for automatic detection.
- The CSV should have columns `class` and `tweet` (or generic text/sentiment columns).
- Screenshots of the dashboard are available after running the app.

---

## 📄 License

MIT License — feel free to use, modify, and distribute.

---

