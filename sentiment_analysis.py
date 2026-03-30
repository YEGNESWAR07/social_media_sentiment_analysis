"""
SentimentScope — Social Media Sentiment Analysis Pipeline
Trains Naive Bayes, Logistic Regression, and LinearSVC on social-media text.
Produces evaluation metrics and dark-themed visualisations.
"""

import os
import re
import sys
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

import nltk

# ── NLTK bootstrap ──────────────────────────────────────────────────
_NLTK_PKGS = ["stopwords", "wordnet", "punkt", "punkt_tab", "omw-1.4"]
for _pkg in _NLTK_PKGS:
    try:
        nltk.download(_pkg, quiet=True)
    except Exception:
        pass

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

warnings.filterwarnings("ignore")
np.random.seed(42)

# ── Colour palette (matches the Streamlit dark UI) ──────────────────
BG_MAIN = "#0A0E1A"
BG_CARD = "#111827"
BG_AXES = "#0F172A"
GRID_CLR = "#1E293B"
TEXT_PRI = "#F1F5F9"
TEXT_SEC = "#94A3B8"
ACCENT = "#4F8EF7"
GREEN = "#10B981"
RED = "#EF4444"
AMBER = "#F59E0B"
BAR_PALETTE = [ACCENT, GREEN, RED, AMBER]
LABEL_MAP = {0: "hate_speech", 1: "offensive", 2: "neither"}
LABEL_MAP_INV = {v: k for k, v in LABEL_MAP.items()}


# =====================================================================
#  DATA LOADING
# =====================================================================

def load_dataset(filepath=None):
    """
    Load data from *filepath* CSV if supplied, otherwise generate a
    synthetic 1 000-row dataset.  Returns a DataFrame with columns
    ``text`` and ``sentiment`` (hate_speech / offensive / neither).
    """
    if filepath and os.path.isfile(filepath):
        df = pd.read_csv(filepath)
        # Twitter hate-speech dataset format
        if "class" in df.columns and "tweet" in df.columns:
            df = df[["tweet", "class"]].copy()
            df.columns = ["text", "sentiment"]
            df["sentiment"] = df["sentiment"].map(LABEL_MAP)
            df.dropna(subset=["text", "sentiment"], inplace=True)
            df.reset_index(drop=True, inplace=True)
            return df
        # Generic: first text-like col + sentiment col
        for col in df.columns:
            if col.lower() in ("text", "tweet", "content", "message"):
                text_col = col
                break
        else:
            text_col = df.columns[0]
        for col in df.columns:
            if col.lower() in ("sentiment", "label", "class", "target"):
                label_col = col
                break
        else:
            label_col = df.columns[-1]
        df = df[[text_col, label_col]].copy()
        df.columns = ["text", "sentiment"]
        df["sentiment"] = df["sentiment"].astype(str).str.lower().str.strip()
        df.dropna(subset=["text", "sentiment"], inplace=True)
        df.reset_index(drop=True, inplace=True)
        return df

    # No synthetic fallback anymore — strictly use real data
    raise FileNotFoundError("SentimentScore requires a valid dataset CSV file (e.g. twitter.csv) to operate.")


# =====================================================================
#  TEXT PREPROCESSING
# =====================================================================

class TextPreprocessor:
    """Clean, tokenise, remove stop-words, and lemmatise raw text."""

    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words("english"))

    # ── atomic helpers ──────────────────────────────────────────────
    def clean_text(self, text: str) -> str:
        text = str(text).lower()
        text = re.sub(r"http\S+|www\.\S+", "", text)       # URLs
        text = re.sub(r"@\w+", "", text)                    # @mentions
        text = re.sub(r"#\w+", "", text)                    # #hashtags
        text = re.sub(r"&\w+;", "", text)                   # HTML entities
        text = re.sub(r"\d+", "", text)                     # numbers
        text = re.sub(r"[^\w\s]", "", text)                 # punctuation
        text = re.sub(r"\s+", " ", text).strip()            # extra spaces
        return text

    def tokenize_and_lemmatize(self, text: str) -> list[str]:
        tokens = word_tokenize(text)
        return [
            self.lemmatizer.lemmatize(t)
            for t in tokens
            if t not in self.stop_words and len(t) > 2
        ]

    def preprocess(self, text: str) -> str:
        # Keep some punctuation that signals sentiment
        text = str(text).lower()
        text = text.replace("!", " [EXCL] ").replace("?", " [QUES] ")
        cleaned = self.clean_text(text)
        tokens = self.tokenize_and_lemmatize(cleaned)
        # Filter very short non-emojis
        return " ".join(tokens)

    def preprocess_series(self, series: pd.Series) -> pd.Series:
        return series.apply(self.preprocess)


# =====================================================================
#  SENTIMENT ANALYZER
# =====================================================================

class SentimentAnalyzer:
    """
    End-to-end analysis: TF-IDF feature extraction, model training,
    evaluation, and prediction.
    """

    def __init__(self):
        self.preprocessor = TextPreprocessor()
        self.vectorizer = TfidfVectorizer(
            max_features=15_000,
            ngram_range=(1, 3),
            sublinear_tf=True,
            min_df=2
        )
        self.models = {
            "Naive Bayes": MultinomialNB(alpha=0.1),
            "Logistic Regression": LogisticRegression(
                max_iter=2000, C=2.0, random_state=42, class_weight="balanced"
            ),
            "LinearSVC (SVM)": LinearSVC(
                max_iter=3000, C=0.5, random_state=42, class_weight="balanced"
            ),
        }
        self.results: dict = {}
        self.best_model_name: str | None = None
        self.best_model = None
        self.label_encoder: dict = LABEL_MAP_INV
        self.label_decoder: dict = LABEL_MAP
        self.X_train = self.X_test = self.y_train = self.y_test = None

    # ── data preparation ────────────────────────────────────────────
    def prepare_data(self, df: pd.DataFrame):
        df = df.copy()
        df["clean_text"] = self.preprocessor.preprocess_series(df["text"])
        # encode labels
        df["label"] = df["sentiment"].map(self.label_encoder)
        df.dropna(subset=["label"], inplace=True)
        df["label"] = df["label"].astype(int)

        X = self.vectorizer.fit_transform(df["clean_text"])
        y = df["label"].values

        self.X_train, self.X_test, self.y_train, self.y_test = \
            train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
        return df

    # ── training ────────────────────────────────────────────────────
    def train_all_models(self):
        best_f1 = -1
        for name, model in self.models.items():
            model.fit(self.X_train, self.y_train)
            preds = model.predict(self.X_test)
            acc = accuracy_score(self.y_test, preds)
            prec = precision_score(self.y_test, preds, average="weighted", zero_division=0)
            rec = recall_score(self.y_test, preds, average="weighted", zero_division=0)
            f1 = f1_score(self.y_test, preds, average="weighted", zero_division=0)
            cm = confusion_matrix(self.y_test, preds)
            cr = classification_report(
                self.y_test, preds,
                target_names=["hate_speech", "offensive", "neither"],
                zero_division=0,
            )
            self.results[name] = {
                "accuracy": acc,
                "precision": prec,
                "recall": rec,
                "f1": f1,
                "confusion_matrix": cm,
                "classification_report": cr,
                "predictions": preds,
            }
            if f1 > best_f1:
                best_f1 = f1
                self.best_model_name = name
                self.best_model = model
        return self.results

    # ── prediction ──────────────────────────────────────────────────
    def predict(self, text: str, model_name: str | None = None):
        model_name = model_name or self.best_model_name
        model = self.models.get(model_name, self.best_model)
        cleaned = self.preprocessor.preprocess(text)
        vec = self.vectorizer.transform([cleaned])
        pred = model.predict(vec)[0]
        return {
            "text": text,
            "cleaned_text": cleaned,
            "sentiment": self.label_decoder.get(pred, "unknown"),
            "model": model_name,
        }

    # ── persistence ─────────────────────────────────────────────────
    def save_model(self, directory: str = "models"):
        os.makedirs(directory, exist_ok=True)
        for name, model in self.models.items():
            safe = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
            with open(os.path.join(directory, f"{safe}.pkl"), "wb") as f:
                pickle.dump(model, f)
        with open(os.path.join(directory, "vectorizer.pkl"), "wb") as f:
            pickle.dump(self.vectorizer, f)
        with open(os.path.join(directory, "preprocessor.pkl"), "wb") as f:
            pickle.dump(self.preprocessor, f)


# =====================================================================
#  VISUALISER
# =====================================================================

class SentimentVisualizer:
    """Dark-themed matplotlib charts that match the SentimentScope UI."""

    CMAP = LinearSegmentedColormap.from_list(
        "scope_blue", ["#0F172A", "#1A2235", "#2A4070", "#4F8EF7"], N=256
    )

    @staticmethod
    def _style_ax(ax, title=""):
        ax.set_facecolor(BG_AXES)
        ax.set_title(title, color=TEXT_PRI, fontsize=12, fontweight="bold", pad=10)
        ax.tick_params(colors=TEXT_SEC, labelsize=9)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.grid(axis="y", color=GRID_CLR, linewidth=0.5, alpha=0.6)

    # ── sentiment distribution ──────────────────────────────────────
    def plot_sentiment_distribution(self, df, save_path="plots"):
        os.makedirs(save_path, exist_ok=True)
        counts = df["sentiment"].value_counts()
        cmap = {"neither": GREEN, "hate_speech": RED, "offensive": AMBER}
        colours = [cmap.get(s, ACCENT) for s in counts.index]

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        fig.patch.set_facecolor(BG_CARD)

        # bar
        ax = axes[0]
        ax.bar(counts.index, counts.values, color=colours, edgecolor="none", width=0.6)
        self._style_ax(ax, "Sentiment Distribution")
        ax.set_ylabel("Count", color=TEXT_SEC, fontsize=10)
        for i, (idx, v) in enumerate(zip(counts.index, counts.values)):
            ax.text(i, v + max(counts.values) * 0.02, str(v),
                    ha="center", color=TEXT_PRI, fontsize=10, fontweight="bold")

        # pie
        ax2 = axes[1]
        ax2.set_facecolor(BG_CARD)
        ax2.pie(
            counts.values, labels=counts.index, colors=colours,
            autopct="%1.1f%%", startangle=140,
            textprops={"color": TEXT_PRI, "fontsize": 10},
            wedgeprops={"edgecolor": BG_CARD, "linewidth": 2},
        )
        ax2.set_title("Sentiment Proportion", color=TEXT_PRI, fontsize=12,
                       fontweight="bold", pad=10)

        plt.tight_layout()
        fig.savefig(os.path.join(save_path, "sentiment_distribution.png"),
                    dpi=150, facecolor=fig.get_facecolor(), bbox_inches="tight")
        plt.close(fig)
        return fig

    # ── model comparison ────────────────────────────────────────────
    def plot_model_comparison(self, results, save_path="plots"):
        os.makedirs(save_path, exist_ok=True)
        metrics_order = ["accuracy", "precision", "recall", "f1"]
        models = list(results.keys())
        x = np.arange(len(metrics_order))
        width = 0.22

        fig, ax = plt.subplots(figsize=(10, 5))
        fig.patch.set_facecolor(BG_CARD)

        for i, model in enumerate(models):
            vals = [results[model][m] for m in metrics_order]
            bars = ax.bar(x + i * width, vals, width, label=model,
                          color=BAR_PALETTE[i], edgecolor="none")
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.008,
                        f"{v:.3f}", ha="center", va="bottom",
                        color=TEXT_PRI, fontsize=8, fontweight="bold")

        ax.set_xticks(x + width)
        ax.set_xticklabels([m.capitalize() for m in metrics_order])
        ax.set_ylim(0, 1.12)
        self._style_ax(ax, "Model Performance Comparison")
        ax.legend(loc="upper right", fontsize=9, facecolor=BG_CARD,
                  edgecolor=GRID_CLR, labelcolor=TEXT_PRI)
        plt.tight_layout()
        fig.savefig(os.path.join(save_path, "model_comparison.png"),
                    dpi=150, facecolor=fig.get_facecolor(), bbox_inches="tight")
        plt.close(fig)
        return fig

    # ── confusion matrices ──────────────────────────────────────────
    def plot_confusion_matrix(self, results, save_path="plots"):
        os.makedirs(save_path, exist_ok=True)
        labels = ["hate_speech", "offensive", "neither"]
        n = len(results)
        fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
        fig.patch.set_facecolor(BG_CARD)
        if n == 1:
            axes = [axes]

        for ax, (name, res) in zip(axes, results.items()):
            cm = res["confusion_matrix"]
            im = ax.imshow(cm, cmap=self.CMAP, aspect="auto")
            ax.set_xticks(range(len(labels)))
            ax.set_yticks(range(len(labels)))
            ax.set_xticklabels(labels, fontsize=9, color=TEXT_SEC)
            ax.set_yticklabels(labels, fontsize=9, color=TEXT_SEC)
            ax.set_xlabel("Predicted", color=TEXT_SEC, fontsize=10)
            ax.set_ylabel("Actual", color=TEXT_SEC, fontsize=10)
            self._style_ax(ax, name)
            ax.grid(False)
            for spine in ax.spines.values():
                spine.set_visible(False)
            # annotate cells
            for ii in range(cm.shape[0]):
                for jj in range(cm.shape[1]):
                    ax.text(jj, ii, str(cm[ii, jj]),
                            ha="center", va="center",
                            color=TEXT_PRI if cm[ii, jj] < cm.max() * 0.7 else BG_MAIN,
                            fontsize=12, fontweight="bold")

        plt.tight_layout()
        fig.savefig(os.path.join(save_path, "confusion_matrices.png"),
                    dpi=150, facecolor=fig.get_facecolor(), bbox_inches="tight")
        plt.close(fig)
        return fig


# =====================================================================
#  CLI ENTRY-POINT
# =====================================================================

def main():
    print("=" * 60)
    print("  SentimentScope — Social Media Sentiment Analysis")
    print("=" * 60)

    # try to find CSV next to this script or one level up
    here = os.path.dirname(os.path.abspath(__file__))
    csv_candidates = [
        os.path.join(here, "twitter.csv"),
        os.path.join(here, "..", "twitter.csv"),
    ]
    csv_path = None
    for c in csv_candidates:
        if os.path.isfile(c):
            csv_path = os.path.abspath(c)
            break

    print(f"\n📂 Loading dataset … (csv={csv_path})")
    df = load_dataset(csv_path)
    print(f"   → {len(df)} samples loaded")
    print(f"   → Classes: {dict(df['sentiment'].value_counts())}")

    analyzer = SentimentAnalyzer()

    print("\n🔧 Preprocessing text …")
    df = analyzer.prepare_data(df)

    print("\n🚀 Training models …")
    results = analyzer.train_all_models()
    for name, r in results.items():
        print(f"   {name:25s}  F1={r['f1']:.4f}  Acc={r['accuracy']:.4f}")

    print(f"\n🏆 Best model: {analyzer.best_model_name} "
          f"(F1={results[analyzer.best_model_name]['f1']:.4f})")

    print("\n💾 Saving models …")
    analyzer.save_model(os.path.join(here, "models"))

    visualizer = SentimentVisualizer()
    plots_dir = os.path.join(here, "plots")

    print("📊 Generating visualisations …")
    visualizer.plot_sentiment_distribution(df, plots_dir)
    visualizer.plot_model_comparison(results, plots_dir)
    visualizer.plot_confusion_matrix(results, plots_dir)

    print("\n✅ Pipeline complete — models in models/, charts in plots/")
    return analyzer, df, results


if __name__ == "__main__":
    main()
