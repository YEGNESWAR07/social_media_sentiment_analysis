"""
SentimentScope — Premium Streamlit Dashboard
A professional SaaS-grade sentiment analysis interface.
"""

import os
import sys
import io
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from collections import Counter

import streamlit as st

# ── ensure local imports work ──────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sentiment_analysis import (
    load_dataset,
    SentimentAnalyzer,
    SentimentVisualizer,
    LABEL_MAP,
    LABEL_MAP_INV,
)

# ===================================================================
#  UI COMPONENTS & THEME IMPORT
# ===================================================================
from ui_factory import (
    render_header,
    metric_card,
    sentiment_badge,
    section_label,
    section_header,
    result_card,
    classification_report_styled,
    render_batch_results,
    inject_global_css,
    BG_MAIN, BG_CARD, BG_CARD2, BORDER, ACCENT, ACCENT_HOVER, 
    GREEN, RED, AMBER, TEXT_PRI, TEXT_SEC, TEXT_MUTED, 
    BG_AXES, GRID_CLR, BAR_PALETTE, SENTIMENT_STYLES
)

st.set_page_config(
    page_title="SentimentScope — Social Media Intelligence",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_global_css()


# ===================================================================
#  CHART HELPERS
# ===================================================================

CMAP_BLUE = LinearSegmentedColormap.from_list(
    "scope_blue", ["#0F172A", "#1A2235", "#2A4070", ACCENT], N=256
)


def _style_ax(ax, title=""):
    ax.set_facecolor(BG_AXES)
    ax.set_title(title, color=TEXT_PRI, fontsize=12, fontweight="bold", pad=10)
    ax.tick_params(colors=TEXT_SEC, labelsize=9)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.grid(axis="y", color=GRID_CLR, linewidth=0.5, alpha=0.6)


def fig_to_streamlit(fig):
    """Render a matplotlib figure into Streamlit with dark bg."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150,
                facecolor=fig.get_facecolor(), bbox_inches="tight")
    buf.seek(0)
    st.image(buf, use_container_width=True)
    plt.close(fig)


# ===================================================================
#  SIDEBAR
# ===================================================================

def render_sidebar():
    with st.sidebar:
        st.markdown(f"""
        <div style="padding:12px 0 16px 0;text-align:center;">
            <span style="font-family:'Space Grotesk',sans-serif;font-weight:700;
                  font-size:1.35rem;color:{TEXT_PRI};">
                <span style="color:{ACCENT};font-size:1.5rem;">●</span> SentimentScope
            </span>
        </div>
        <hr style="border:none;border-top:1px solid {BORDER};margin:0 0 16px 0;"/>
        """, unsafe_allow_html=True)

        # ── DATA SOURCE ──────────────────────────────────────────
        st.markdown(section_label("DATA SOURCE"), unsafe_allow_html=True)
        uploaded = st.file_uploader("Upload CSV", type=["csv"], label_visibility="collapsed")
        use_local = st.checkbox("Use local twitter.csv", value=True)

        st.markdown(f'<hr style="border:none;border-top:1px solid {BORDER};margin:16px 0;"/>', unsafe_allow_html=True)

        # ── TRAINING ─────────────────────────────────────────────
        st.markdown(section_label("TRAINING"), unsafe_allow_html=True)
        train_btn = st.button("🚀  Train AI Models", use_container_width=True)

        st.markdown(f'<hr style="border:none;border-top:1px solid {BORDER};margin:16px 0;"/>', unsafe_allow_html=True)

        # ── BEST MODEL ───────────────────────────────────────────
        if st.session_state.get("trained"):
            st.markdown(section_label("BEST MODEL"), unsafe_allow_html=True)
            best = st.session_state["best_model_name"]
            best_f1 = st.session_state["results"][best]["f1"]
            st.markdown(f"""
            <div style="padding:10px 14px;background:{BG_CARD};border-radius:10px;
                 border:1px solid {BORDER};margin-bottom:10px;">
                <span style="font-family:'Space Grotesk',sans-serif;font-weight:700;
                      font-size:1rem;color:{ACCENT};">{best}</span>
                <div style="font-family:'Space Grotesk',sans-serif;font-weight:700;
                     font-size:1.8rem;color:{TEXT_PRI};margin-top:4px;">
                    F1 {best_f1:.4f}
                </div>
            </div>
            """, unsafe_allow_html=True)

        # ── DATASET INFO ─────────────────────────────────────────
        if st.session_state.get("df") is not None:
            st.markdown(section_label("DATASET INFO"), unsafe_allow_html=True)
            df_info = st.session_state["df"]
            total = len(df_info)
            counts = df_info["sentiment"].value_counts()
            
            html_parts = [f"""
            <div style="padding:10px 14px;background:{BG_CARD};border-radius:10px;
                 border:1px solid {BORDER};">
                <div style="font-family:'DM Sans';font-size:0.82rem;color:{TEXT_SEC};margin-bottom:6px;">
                    Total: <span style="color:{TEXT_PRI};font-weight:600;">{total:,}</span>
                </div>
            """]
            
            for cls_name, cnt in counts.items():
                s = SENTIMENT_STYLES.get(cls_name, SENTIMENT_STYLES["neither"])
                pct = cnt / total * 100
                html_parts.append(f"""
                <div style="display:flex;align-items:center;gap:8px;margin:4px 0;">
                    <span style="display:inline-block;width:8px;height:8px;border-radius:50%;
                          background:{s['fg']};"></span>
                    <span style="font-family:'DM Sans';font-size:0.8rem;color:{TEXT_SEC};flex:1;">
                        {cls_name}
                    </span>
                    <span style="font-family:'JetBrains Mono';font-size:0.78rem;color:{TEXT_PRI};">
                        {cnt:,} ({pct:.1f}%)
                    </span>
                </div>
                """)
            
            html_parts.append("</div>")
            st.markdown("".join(html_parts), unsafe_allow_html=True)

    return uploaded, use_local, train_btn


# ===================================================================
#  TAB 1 — PREDICT
# ===================================================================

def tab_predict():
    if not st.session_state.get("trained"):
        st.markdown(f"""<div style="text-align:center;padding:60px 20px;">
            <span style="font-size:3rem;">🔮</span>
            <div style="font-family:'Space Grotesk',sans-serif;font-size:1.3rem;
                 font-weight:600;color:{TEXT_PRI};margin:16px 0 8px 0;">
                Train models first
            </div>
            <div style="font-family:'DM Sans';font-size:0.9rem;color:{TEXT_SEC};">
                Use the sidebar to load data and train the ML pipeline.
            </div>
        </div>""", unsafe_allow_html=True)
        return

    analyzer: SentimentAnalyzer = st.session_state["analyzer"]

    # ── Two-column layout ────────────────────────────────────────
    st.markdown(section_header("Single Text Analysis"), unsafe_allow_html=True)
    col_left, col_right = st.columns([3, 2], gap="large")

    with col_left:
        st.markdown(section_label("ANALYZE TEXT"), unsafe_allow_html=True)
        text_input = st.text_area(
            "text_input",
            placeholder="Paste a tweet, review, or comment…",
            height=130,
            label_visibility="collapsed",
        )
        st.markdown(section_label("SELECT MODEL"), unsafe_allow_html=True)
        model_choice = st.radio(
            "model_select",
            list(analyzer.models.keys()),
            horizontal=True,
            label_visibility="collapsed",
        )

        if st.button("⚡  Run Analysis", use_container_width=True):
            if text_input.strip():
                result = analyzer.predict(text_input, model_choice)
                st.session_state["single_result"] = result

    with col_right:
        if st.session_state.get("single_result"):
            r = st.session_state["single_result"]
            cleaned_preview = r['cleaned_text'][:200]
            st.markdown(result_card(r['sentiment'], cleaned_preview, r['model']), unsafe_allow_html=True)

    # ── Batch Analysis ───────────────────────────────────────────
    st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
    with st.expander("📋  Batch Analysis — Analyze Multiple Texts"):
        batch_text = st.text_area(
            "batch_input",
            placeholder="Enter one text per line…",
            height=120,
            label_visibility="collapsed",
            key="batch_ta",
        )
        if st.button("🔍  Analyze Batch", key="batch_btn"):
            lines = [l.strip() for l in batch_text.strip().split("\n") if l.strip()]
            if lines:
                batch_results = [analyzer.predict(l) for l in lines]
                st.session_state["batch_results"] = batch_results

        if st.session_state.get("batch_results"):
            br = st.session_state["batch_results"]
            st.markdown(section_header(f"Batch Analysis Results ({len(br)})"), unsafe_allow_html=True)
            st.markdown(render_batch_results(br), unsafe_allow_html=True)

            # summary donut
            from collections import Counter
            sents = Counter([r["sentiment"] for r in br])
            labels = list(sents.keys())
            values = list(sents.values())
            cmap_map = {"neither": GREEN, "hate_speech": RED, "offensive": AMBER}
            colours = [cmap_map.get(l, ACCENT) for l in labels]
            
            st.markdown("<div style='height:30px;'></div>", unsafe_allow_html=True)
            st.markdown(section_label("Inferred Distribution"), unsafe_allow_html=True)
            
            fig, ax = plt.subplots(figsize=(10, 3))
            fig.patch.set_facecolor(BG_CARD)
            ax.set_facecolor(BG_CARD)
            ax.pie(values, labels=labels, colors=colours, autopct="%1.1f%%",
                   startangle=140, textprops={"color": TEXT_PRI, "fontsize": 9},
                   wedgeprops={"edgecolor": BG_CARD, "linewidth": 2, "width": 0.4})
            plt.tight_layout()
            st.pyplot(fig)



# ===================================================================
#  TAB 2 — PERFORMANCE
# ===================================================================

def tab_performance():
    if not st.session_state.get("trained"):
        st.markdown(f"""<div style="text-align:center;padding:60px 20px;">
            <span style="font-size:3rem;">📊</span>
            <div style="font-family:'Space Grotesk';font-size:1.3rem;font-weight:600;
                 color:{TEXT_PRI};margin:16px 0 8px 0;">No results yet</div>
            <div style="font-family:'DM Sans';font-size:0.9rem;color:{TEXT_SEC};">
                Train models to see performance metrics.
            </div>
        </div>""", unsafe_allow_html=True)
        return

    results = st.session_state["results"]
    best = st.session_state["best_model_name"]
    br = results[best]

    # ── Top metric cards ─────────────────────────────────────────
    st.markdown(section_header(f"Best Model — {best}"), unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(metric_card("Accuracy", f"{br['accuracy']:.4f}", ACCENT, "🎯"),
                    unsafe_allow_html=True)
    with c2:
        st.markdown(metric_card("Precision", f"{br['precision']:.4f}", GREEN, "🔬"),
                    unsafe_allow_html=True)
    with c3:
        st.markdown(metric_card("Recall", f"{br['recall']:.4f}", AMBER, "📡"),
                    unsafe_allow_html=True)
    with c4:
        st.markdown(metric_card("F1 Score", f"{br['f1']:.4f}", RED, "⚡"),
                    unsafe_allow_html=True)

    st.markdown("<div style='height:24px;'></div>", unsafe_allow_html=True)

    # ── Model comparison chart ───────────────────────────────────
    st.markdown(section_header("Model Comparison"), unsafe_allow_html=True)
    metrics_order = ["accuracy", "precision", "recall", "f1"]
    models = list(results.keys())
    x = np.arange(len(metrics_order))
    width = 0.22

    fig, ax = plt.subplots(figsize=(11, 5))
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
    _style_ax(ax, "Performance Metrics (All Models)")
    ax.legend(loc="upper right", fontsize=9, facecolor=BG_CARD,
              edgecolor=GRID_CLR, labelcolor=TEXT_PRI)
    fig_to_streamlit(fig)

    st.markdown("<div style='height:24px;'></div>", unsafe_allow_html=True)

    # ── Confusion matrices ───────────────────────────────────────
    st.markdown(section_header("Confusion Matrices"), unsafe_allow_html=True)
    cols = st.columns(len(models))
    labels_cm = ["hate_speech", "offensive", "neither"]
    for col, (name, res) in zip(cols, results.items()):
        with col:
            cm = res["confusion_matrix"]
            fig2, ax2 = plt.subplots(figsize=(5, 4.5))
            fig2.patch.set_facecolor(BG_CARD)
            im = ax2.imshow(cm, cmap=CMAP_BLUE, aspect="auto")
            ax2.set_xticks(range(len(labels_cm)))
            ax2.set_yticks(range(len(labels_cm)))
            ax2.set_xticklabels(labels_cm, fontsize=8, color=TEXT_SEC)
            ax2.set_yticklabels(labels_cm, fontsize=8, color=TEXT_SEC)
            ax2.set_xlabel("Predicted", color=TEXT_SEC, fontsize=9)
            ax2.set_ylabel("Actual", color=TEXT_SEC, fontsize=9)
            _style_ax(ax2, name)
            ax2.grid(False)
            for ii in range(cm.shape[0]):
                for jj in range(cm.shape[1]):
                    ax2.text(jj, ii, str(cm[ii, jj]), ha="center", va="center",
                             color=TEXT_PRI if cm[ii, jj] < cm.max() * 0.7 else BG_MAIN,
                             fontsize=11, fontweight="bold")
            fig_to_streamlit(fig2)
            # model badge
            acc_str = f"{res['accuracy']:.4f}"
            st.markdown(f"""<div style="text-align:center;margin-top:4px;">
                <span style="font-family:'Space Grotesk';font-size:0.88rem;font-weight:600;
                      color:{ACCENT};">{name}</span>
                <span style="margin-left:8px;padding:3px 10px;border-radius:12px;
                      background:{BG_CARD2};font-family:'JetBrains Mono';font-size:0.76rem;
                      color:{GREEN};">Acc {acc_str}</span>
            </div>""", unsafe_allow_html=True)


# ===================================================================
#  TAB 3 — INSIGHTS
# ===================================================================

def tab_insights():
    if not st.session_state.get("trained"):
        st.markdown(f"""<div style="text-align:center;padding:60px 20px;">
            <span style="font-size:3rem;">💡</span>
            <div style="font-family:'Space Grotesk';font-size:1.3rem;font-weight:600;
                 color:{TEXT_PRI};margin:16px 0 8px 0;">No data yet</div>
            <div style="font-family:'DM Sans';font-size:0.9rem;color:{TEXT_SEC};">
                Train models to unlock insights.
            </div>
        </div>""", unsafe_allow_html=True)
        return

    df = st.session_state["df"]
    results = st.session_state["results"]
    analyzer: SentimentAnalyzer = st.session_state["analyzer"]

    # ── Row 1: distribution charts ───────────────────
    st.markdown(section_header("Sentiment Distribution"), unsafe_allow_html=True)
    counts = df["sentiment"].value_counts()
    cmap_map = {"neither": GREEN, "hate_speech": RED, "offensive": AMBER}
    colours = [cmap_map.get(s, ACCENT) for s in counts.index]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    fig.patch.set_facecolor(BG_CARD)

    ax = axes[0]
    ax.bar(counts.index, counts.values, color=colours, edgecolor="none", width=0.6)
    _style_ax(ax, "Count by Sentiment")
    ax.set_ylabel("Count", color=TEXT_SEC, fontsize=10)
    for i, (idx, v) in enumerate(zip(counts.index, counts.values)):
        ax.text(i, v + max(counts.values) * 0.02, f"{v:,}",
                ha="center", color=TEXT_PRI, fontsize=10, fontweight="bold")

    ax2 = axes[1]
    ax2.set_facecolor(BG_CARD)
    ax2.pie(counts.values, labels=counts.index, colors=colours,
            autopct="%1.1f%%", startangle=140,
            textprops={"color": TEXT_PRI, "fontsize": 10},
            wedgeprops={"edgecolor": BG_CARD, "linewidth": 2})
    ax2.set_title("Proportion", color=TEXT_PRI, fontsize=12, fontweight="bold", pad=10)
    plt.tight_layout()
    fig_to_streamlit(fig)
    
    st.markdown("<div style='height:24px;'></div>", unsafe_allow_html=True)

    # ── Row 2: Top Words per sentiment ───────────────────
    st.markdown(section_header("Top Words per Sentiment"), unsafe_allow_html=True)
    sentiment_classes = ["hate_speech", "offensive", "neither"]
    colors_per = {"neither": GREEN, "hate_speech": RED, "offensive": AMBER}
    
    fig_w, axes_w = plt.subplots(1, 3, figsize=(11, 3.5))
    fig_w.patch.set_facecolor(BG_CARD)
    
    for i, cls in enumerate(sentiment_classes):
        subset = df[df["sentiment"] == cls]
        ax_curr = axes_w[i]
        ax_curr.set_facecolor(BG_CARD)
        
        if "clean_text" in subset.columns:
            all_words = " ".join(subset["clean_text"].dropna()).split()
        else:
            all_words = " ".join(subset["text"].dropna().apply(
                analyzer.preprocessor.preprocess)).split()
        top = Counter(all_words).most_common(10)
        
        if not top:
            _style_ax(ax_curr, f"{cls.capitalize()} (No Data)")
            continue
            
        words_list = [w for w, c in top]
        counts_list = [c for w, c in top]
        
        ax_curr.barh(words_list[::-1], counts_list[::-1],
                     color=colors_per.get(cls, ACCENT), edgecolor="none", height=0.6)
        _style_ax(ax_curr, f"{cls.capitalize()}")
        ax_curr.grid(False)
        ax_curr.tick_params(axis="x", colors=TEXT_SEC, labelsize=8)
        ax_curr.tick_params(axis="y", colors=TEXT_SEC, labelsize=8)
        
    plt.tight_layout()
    fig_to_streamlit(fig_w)

    # ── Dataset stats ────────────────────────────────────────────
    st.markdown("<div style='height:24px;'></div>", unsafe_allow_html=True)
    st.markdown(section_header("Dataset Statistics"), unsafe_allow_html=True)
    total = len(df)
    counts2 = df["sentiment"].value_counts()
    bars_html = ""
    for cls_name in ["hate_speech", "offensive", "neither"]:
        cnt = counts2.get(cls_name, 0)
        pct = cnt / total * 100 if total > 0 else 0
        s = SENTIMENT_STYLES.get(cls_name, SENTIMENT_STYLES["neither"])
        bars_html += f"""<div style="margin:8px 0;">
            <div style="display:flex;justify-content:space-between;margin-bottom:4px;">
                <span style="font-family:'DM Sans';font-size:0.85rem;color:{TEXT_PRI};">{cls_name.capitalize()}</span>
                <span style="font-family:'JetBrains Mono';font-size:0.82rem;color:{TEXT_SEC};">{cnt:,} ({pct:.1f}%)</span>
            </div>
            <div style="height:8px;background:{BG_AXES};border-radius:4px;overflow:hidden;">
                <div style="width:{pct}%;height:100%;background:{s['fg']};border-radius:4px;
                     transition:width 0.6s ease;"></div>
            </div>
        </div>"""
    
    st.markdown(f"""
    <div style="background:{BG_CARD};border-radius:14px;padding:24px;
         border:1px solid {BORDER};box-shadow:0 4px 24px rgba(0,0,0,0.4);">
        <div style="font-family:'JetBrains Mono';font-size:0.85rem;color:{TEXT_SEC};margin-bottom:12px;">
            Total Samples: <span style="color:{TEXT_PRI};font-weight:600;">{total:,}</span>
        </div>{bars_html}</div>
    """, unsafe_allow_html=True)

    # ── Classification Report ────────────────────────────────────
    st.markdown("<div style='height:24px;'></div>", unsafe_allow_html=True)
    for name, res in results.items():
        st.markdown(classification_report_styled(name, res["classification_report"]), 
                    unsafe_allow_html=True)


# ===================================================================
#  MAIN
# ===================================================================

def main():
    trained = st.session_state.get("trained", False)
    st.markdown(render_header(trained), unsafe_allow_html=True)
    uploaded, use_local, train_btn = render_sidebar()

    # ── Initialise session ───────────────────────────────────────
    for key, default in [
        ("trained", False), ("df", None), ("analyzer", None),
        ("results", None), ("best_model_name", None),
        ("single_result", None), ("batch_results", None),
    ]:
        if key not in st.session_state:
            st.session_state[key] = default

    # ── Training logic ───────────────────────────────────────────
    if train_btn:
        with st.spinner("🔧 Preprocessing and training — please wait…"):
            # load data
            if uploaded is not None:
                import tempfile
                import shutil
                with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
                    tmp.write(uploaded.getbuffer())
                    csv_path = tmp.name
                df = load_dataset(csv_path)
                os.unlink(csv_path)
            elif use_local:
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
                
                if csv_path:
                    df = load_dataset(csv_path)
                else:
                    st.error("❌ twitter.csv not found in local directory.")
                    return
            else:
                st.info("ℹ️ Please upload a dataset or select local twitter.csv.")
                return

            analyzer = SentimentAnalyzer()
            df = analyzer.prepare_data(df)
            results = analyzer.train_all_models()
            analyzer.save_model(os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "models"
            ))

            st.session_state.update({
                "trained": True,
                "df": df,
                "analyzer": analyzer,
                "results": results,
                "best_model_name": analyzer.best_model_name,
                "single_result": None,
                "batch_results": None,
            })

        st.toast("✅ Training complete!", icon="🎉")
        st.rerun()

    # ── Tabs ─────────────────────────────────────────────────────
    tab1, tab2, tab3 = st.tabs(["⚡ Predict", "📊 Performance", "💡 Insights"])
    with tab1:
        tab_predict()
    with tab2:
        tab_performance()
    with tab3:
        tab_insights()


if __name__ == "__main__":
    main()
