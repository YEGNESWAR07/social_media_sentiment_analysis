"""
SentimentScope — UI Factory  (complete rewrite)
================================================
All public functions render directly via st.markdown(unsafe_allow_html=True)
and return NOTHING (None).

CRITICAL CALLER RULES:
  ✅  render_header(trained=True)           # correct
  ❌  st.markdown(render_header(trained))   # prints "None" on screen
  ❌  x = render_header(trained); st.write(x)  # prints "None" on screen

The word "None" appearing on screen is always caused by writing the return
value of one of these functions.  They all return None implicitly.
"""

import html as _html_lib
import os
import streamlit as st

# ══════════════════════════════════════════════════════════════
#  THEME
# ══════════════════════════════════════════════════════════════
BG_MAIN      = "#0A0E1A"
BG_CARD      = "#111827"
BG_CARD2     = "#1A2235"
BORDER       = "#1F2D45"
ACCENT       = "#4F8EF7"
ACCENT_HOVER = "#3A7AE4"
GREEN        = "#10B981"
RED          = "#EF4444"
AMBER        = "#F59E0B"
TEXT_PRI     = "#F1F5F9"
TEXT_SEC     = "#94A3B8"
TEXT_MUTED   = "#475569"
BG_AXES      = "#0F172A"
SIDEBAR_BG   = "#0D1321"
GRID_CLR     = "#1E293B"
BAR_PALETTE  = [ACCENT, GREEN, AMBER, RED, "#8B5CF6"]

SENTIMENT_STYLES = {
    "hate_speech": {"bg": "#3B0A0A", "fg": RED,   "icon": "🚨", "border": RED},
    "offensive":   {"bg": "#3B1A03", "fg": AMBER,  "icon": "⚠️",  "border": AMBER},
    "neither":     {"bg": "#053d2f", "fg": GREEN,  "icon": "✅", "border": GREEN},
}

# ══════════════════════════════════════════════════════════════
#  PRIVATE HELPERS
# ══════════════════════════════════════════════════════════════

def _e(v) -> str:
    """HTML-escape any value."""
    return _html_lib.escape(str(v))


def _show(html: str) -> None:
    """Render HTML.  Returns None — never assign or pass this to st.markdown."""
    st.markdown(html, unsafe_allow_html=True)


def _mini_bar(pct: float, color: str) -> str:
    p = max(0.0, min(100.0, float(pct)))
    return (
        '<div style="width:100%;height:5px;background:' + BORDER + ';'
        'border-radius:3px;margin-top:4px;">'
        '<div style="width:' + f"{p:.1f}" + '%;height:100%;background:' + color + ';'
        'border-radius:3px;"></div></div>'
    )


def _stat_box(label: str, value: str, color: str = TEXT_PRI) -> str:
    return (
        '<div style="background:' + BG_CARD2 + ';border-radius:8px;padding:11px 13px;">'
        '<div style="font-size:0.66rem;color:' + TEXT_MUTED + ';text-transform:uppercase;'
        'letter-spacing:0.06em;margin-bottom:3px;">' + _e(label) + '</div>'
        '<div style="font-size:1.1rem;font-weight:700;color:' + color + ';">'
        + _e(value) + '</div></div>'
    )


# ══════════════════════════════════════════════════════════════
#  CSS INJECTION
# ══════════════════════════════════════════════════════════════

def inject_global_css() -> None:
    """Call once at the top of your app before any other st.* calls."""
    try:
        base = os.path.dirname(os.path.abspath(__file__))
    except NameError:
        base = os.getcwd()
    path = os.path.join(base, "style.css")
    if os.path.exists(path):
        css = open(path, encoding="utf-8").read()
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  PAGE HEADER
# ══════════════════════════════════════════════════════════════

def render_header(trained: bool) -> None:
    """
    Renders the top dashboard header.
    Usage:  render_header(trained=True)
    """
    dot   = GREEN if trained else AMBER
    label = "Models Ready" if trained else "Awaiting Training"

    _show(
        '<div style="display:flex;align-items:center;justify-content:space-between;'
        'padding:10px 0 6px 0;">'
        '<div>'
        '<div style="font-family:Space Grotesk,sans-serif;font-weight:700;'
        'font-size:2rem;color:' + TEXT_PRI + ';letter-spacing:-0.02em;">'
        '🔮 SentimentScope</div>'
        '<div style="font-size:0.88rem;color:' + TEXT_SEC + ';margin-top:3px;">'
        'Social Media Intelligence Dashboard</div>'
        '</div>'
        '<div style="display:flex;align-items:center;gap:7px;background:' + BG_CARD + ';'
        'border:1px solid ' + BORDER + ';border-radius:20px;padding:5px 16px;">'
        '<span style="width:7px;height:7px;border-radius:50%;background:' + dot + ';'
        'display:inline-block;"></span>'
        '<span style="font-size:0.8rem;font-weight:500;color:' + dot + ';">'
        + _e(label) + '</span>'
        '</div></div>'
        '<div style="height:2px;border-radius:2px;margin:10px 0 28px 0;'
        'background:linear-gradient(90deg,' + ACCENT + ',' + GREEN + ',' + AMBER + ',' + RED + ');"></div>'
    )


# ══════════════════════════════════════════════════════════════
#  METRIC CARDS
# ══════════════════════════════════════════════════════════════

def metric_card(label: str, value: str,
                accent: str = ACCENT, icon: str = "📊") -> None:
    """
    Renders a single metric card.
    Usage:  metric_card("Accuracy", "94.2%", accent=GREEN, icon="🎯")
    """
    _show(
        '<div style="background:' + BG_CARD + ';border-radius:12px;padding:18px 20px;'
        'border:1px solid ' + BORDER + ';border-top:3px solid ' + accent + ';">'
        '<div style="display:flex;justify-content:space-between;align-items:center;">'
        '<div>'
        '<div style="font-size:0.7rem;font-weight:600;letter-spacing:0.05em;'
        'text-transform:uppercase;color:' + TEXT_MUTED + ';margin-bottom:4px;">'
        + _e(label) + '</div>'
        '<div style="font-family:Space Grotesk,sans-serif;font-weight:700;'
        'font-size:1.75rem;color:' + TEXT_PRI + ';">' + _e(value) + '</div>'
        '</div>'
        '<span style="font-size:1.5rem;">' + icon + '</span>'
        '</div></div>'
    )


def metric_row(cards: list) -> None:
    """
    Renders multiple metric cards side-by-side.
    cards = [{"label":..., "value":..., "accent":..., "icon":...}, ...]
    """
    if not cards:
        return
    cols = st.columns(len(cards))
    for col, c in zip(cols, cards):
        with col:
            metric_card(c.get("label", ""), c.get("value", ""),
                        c.get("accent", ACCENT), c.get("icon", "📊"))


# ══════════════════════════════════════════════════════════════
#  SECTION HELPERS
# ══════════════════════════════════════════════════════════════

def section_label(text: str) -> None:
    _show(
        '<div style="font-size:0.7rem;font-weight:600;letter-spacing:0.06em;'
        'text-transform:uppercase;color:' + TEXT_MUTED + ';margin:16px 0 8px 0;">'
        + _e(text) + '</div>'
    )


def section_header(text: str) -> None:
    _show(
        '<div style="font-family:Space Grotesk,sans-serif;font-size:1.1rem;'
        'font-weight:600;color:' + TEXT_PRI + ';margin:18px 0 12px 0;">'
        + _e(text) + '</div>'
    )


# ══════════════════════════════════════════════════════════════
#  SENTIMENT BADGE
# ══════════════════════════════════════════════════════════════

def _badge_html(sentiment: str, large: bool = True) -> str:
    """Pure HTML string — does NOT call st.markdown. Safe to embed in larger HTML."""
    s  = SENTIMENT_STYLES.get(str(sentiment), SENTIMENT_STYLES["neither"])
    h  = "40px" if large else "26px"
    fs = "0.9rem" if large else "0.72rem"
    px = "20px" if large else "10px"
    return (
        '<span style="display:inline-flex;align-items:center;height:' + h + ';'
        'padding:0 ' + px + ';border-radius:20px;background:' + s["bg"] + ';'
        'border:1px solid ' + s["border"] + ';">'
        '<span style="font-family:Space Grotesk,sans-serif;font-weight:700;'
        'font-size:' + fs + ';color:' + s["fg"] + ';text-transform:uppercase;'
        'letter-spacing:0.04em;">' + s["icon"] + ' ' + _e(sentiment) + '</span>'
        '</span>'
    )


def sentiment_badge(sentiment: str, large: bool = True) -> None:
    """Renders a sentiment badge. Usage:  sentiment_badge("offensive")"""
    _show(_badge_html(sentiment, large))


# ══════════════════════════════════════════════════════════════
#  RESULT CARD
# ══════════════════════════════════════════════════════════════

def result_card(sentiment: str, cleaned_text: str, model_name: str) -> None:
    """
    Renders the single-prediction result card.
    Usage:  result_card("hate_speech", cleaned, "Logistic Regression")
    """
    s = SENTIMENT_STYLES.get(str(sentiment), SENTIMENT_STYLES["neither"])
    _show(
        '<div style="background:' + BG_CARD + ';border-radius:14px;padding:28px;'
        'border:1px solid ' + BORDER + ';text-align:center;">'
        '<div style="font-size:0.7rem;font-weight:600;letter-spacing:0.06em;'
        'text-transform:uppercase;color:' + TEXT_MUTED + ';margin-bottom:16px;">'
        'PREDICTION RESULT</div>'
        '<div style="margin-bottom:20px;">' + _badge_html(sentiment, large=True) + '</div>'
        '<div style="text-align:left;">'
        '<div style="font-size:0.68rem;color:' + TEXT_MUTED + ';text-transform:uppercase;'
        'letter-spacing:0.06em;margin-bottom:6px;">Cleaned Text</div>'
        '<div style="font-family:JetBrains Mono,monospace;font-size:0.82rem;'
        'color:' + TEXT_SEC + ';background:' + BG_AXES + ';padding:14px;'
        'border-radius:8px;word-break:break-word;border:1px solid ' + BORDER + ';'
        'line-height:1.6;">' + _e(cleaned_text) + '</div>'
        '<div style="font-size:0.74rem;color:' + TEXT_MUTED + ';margin-top:10px;">'
        'Model: <span style="color:' + ACCENT + ';font-weight:600;">'
        + _e(model_name) + '</span></div>'
        '</div></div>'
    )


# ══════════════════════════════════════════════════════════════
#  CLASSIFICATION REPORT
# ══════════════════════════════════════════════════════════════

def classification_report_styled(name: str, report_str: str,
                                  accuracy: float | None = None) -> None:
    """
    Parses an sklearn classification_report string and renders a styled HTML table.
    Built entirely without nested f-strings to prevent raw-tag bleed-through.

    Usage:
        classification_report_styled("Logistic Regression", report_text, accuracy=0.921)
    """
    rows = []
    for line in (report_str or "").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        if parts[0] in ("accuracy", "macro", "weighted"):
            continue
        try:
            rows.append({
                "cls": parts[0],
                "p":   float(parts[1]),
                "r":   float(parts[2]),
                "f1":  float(parts[3]),
                "sup": parts[4],
            })
        except (ValueError, IndexError):
            continue

    if not rows:
        st.warning(f'Could not parse the classification report for "{name}".')
        return

    # Header
    th_style = (
        'padding:9px 12px;font-size:0.7rem;color:' + TEXT_MUTED + ';'
        'text-transform:uppercase;letter-spacing:0.05em;font-weight:500;'
        'border-bottom:1px solid ' + BORDER + ';'
    )
    header = ''.join(
        '<th style="' + th_style + '">' + h + '</th>'
        for h in ("Class", "Precision", "Recall", "F1-Score", "Support")
    )

    # Body
    body = ""
    for i, r in enumerate(rows):
        s      = SENTIMENT_STYLES.get(r["cls"], SENTIMENT_STYLES["neither"])
        bg     = BG_AXES if i % 2 == 0 else "transparent"
        label  = r["cls"].replace("_", " ").capitalize()
        bar    = _mini_bar(r["f1"] * 100, s["fg"])

        td     = 'padding:10px 12px;'
        body  += (
            '<tr style="background:' + bg + ';">'
            '<td style="' + td + 'color:' + TEXT_PRI + ';font-weight:600;">' + _e(label) + '</td>'
            '<td style="' + td + 'color:' + TEXT_SEC + ';font-family:JetBrains Mono,monospace;">' + f'{r["p"]:.3f}' + '</td>'
            '<td style="' + td + 'color:' + TEXT_SEC + ';font-family:JetBrains Mono,monospace;">' + f'{r["r"]:.3f}' + '</td>'
            '<td style="' + td + 'font-family:JetBrains Mono,monospace;">'
            '<span style="color:' + s["fg"] + ';font-weight:700;">' + f'{r["f1"]:.3f}' + '</span>'
            + bar + '</td>'
            '<td style="' + td + 'color:' + TEXT_MUTED + ';font-family:JetBrains Mono,monospace;">' + _e(r["sup"]) + '</td>'
            '</tr>'
        )

    # Accuracy footer
    footer = ""
    if accuracy is not None:
        c = GREEN if accuracy >= 0.85 else (AMBER if accuracy >= 0.70 else RED)
        footer = (
            '<tr style="border-top:2px solid ' + BORDER + ';background:' + BG_CARD2 + ';">'
            '<td colspan="2" style="padding:10px 12px;color:' + TEXT_SEC + ';font-weight:600;">'
            'Overall Accuracy</td>'
            '<td colspan="3" style="padding:10px 12px;text-align:center;">'
            '<span style="font-family:Space Grotesk,sans-serif;font-size:1.1rem;'
            'font-weight:700;color:' + c + ';">' + f'{accuracy * 100:.2f}%' + '</span>'
            '</td></tr>'
        )

    _show(
        '<div style="background:' + BG_CARD + ';border-radius:14px;padding:22px;'
        'border:1px solid ' + BORDER + ';margin-bottom:22px;overflow:hidden;">'
        '<div style="font-family:Space Grotesk,sans-serif;font-size:0.92rem;'
        'font-weight:600;color:' + ACCENT + ';margin-bottom:14px;">'
        '📋 ' + _e(name) + ' — Classification Report</div>'
        '<div style="overflow-x:auto;">'
        '<table style="width:100%;border-collapse:collapse;text-align:left;">'
        '<thead><tr>' + header + '</tr></thead>'
        '<tbody>' + body + footer + '</tbody>'
        '</table></div></div>'
    )


# ══════════════════════════════════════════════════════════════
#  BATCH RESULTS
# ══════════════════════════════════════════════════════════════

def render_batch_results(batch_results: list) -> None:
    """
    Renders batch analysis results as a scrollable card list.

    Each item: {"text": str, "cleaned_text": str, "sentiment": str}
    Usage:  render_batch_results(results)
    """
    if not batch_results:
        render_empty_state("📭", "No results yet",
                           "Run batch analysis to see results here.")
        return

    cards = ""
    for i, r in enumerate(batch_results):
        bg    = BG_CARD2 if i % 2 == 0 else BG_CARD
        badge = _badge_html(r.get("sentiment", "neither"), large=False)
        orig  = _e(r.get("text", ""))
        clean = _e(r.get("cleaned_text", "")[:90])
        cards += (
            '<div style="background:' + bg + ';padding:14px 18px;border-radius:10px;'
            'margin-bottom:7px;border:1px solid ' + BORDER + ';'
            'display:flex;align-items:flex-start;gap:14px;">'
            '<div style="flex-shrink:0;padding-top:2px;">' + badge + '</div>'
            '<div style="flex:1;min-width:0;">'
            '<div style="font-size:0.88rem;color:' + TEXT_PRI + ';'
            'line-height:1.5;margin-bottom:5px;">' + orig + '</div>'
            '<div style="font-family:JetBrains Mono,monospace;font-size:0.68rem;'
            'color:' + TEXT_MUTED + ';white-space:nowrap;overflow:hidden;'
            'text-overflow:ellipsis;">PREPROCESSED: ' + clean + '…</div>'
            '</div></div>'
        )

    _show(
        '<div style="max-height:580px;overflow-y:auto;padding-right:4px;'
        'margin-top:12px;scrollbar-width:thin;">' + cards + '</div>'
    )


# ══════════════════════════════════════════════════════════════
#  SIDEBAR  — simple, modern, native Streamlit collapse
# ══════════════════════════════════════════════════════════════

def sidebar_logo() -> None:
    """
    Brand header at the top of the sidebar.
    Call inside `with st.sidebar:`.
    Collapse/expand button is Streamlit-native (styled in style.css).
    """
    _show(
        '<div style="padding:16px 0 12px 0;">'
        '<div style="font-family:Space Grotesk,sans-serif;font-weight:700;'
        'font-size:1.1rem;color:' + TEXT_PRI + ';">🔮 SentimentScope</div>'
        '<div style="font-size:0.7rem;color:' + TEXT_MUTED + ';margin-top:2px;">'
        'Social Media Intelligence</div>'
        '<div style="height:1px;background:' + BORDER + ';margin-top:12px;"></div>'
        '</div>'
    )


def sidebar_divider(label: str = "") -> None:
    """Thin divider with optional label. Call inside `with st.sidebar:`."""
    if label:
        _show(
            '<div style="display:flex;align-items:center;gap:8px;margin:16px 0 10px 0;">'
            '<div style="flex:1;height:1px;background:' + BORDER + ';"></div>'
            '<span style="font-size:0.62rem;color:' + TEXT_MUTED + ';'
            'text-transform:uppercase;letter-spacing:0.07em;">' + _e(label) + '</span>'
            '<div style="flex:1;height:1px;background:' + BORDER + ';"></div>'
            '</div>'
        )
    else:
        _show('<div style="height:1px;background:' + BORDER + ';margin:12px 0;"></div>')


def sidebar_dataset_info(df) -> None:
    """
    Renders a compact dataset summary inside the sidebar.
    Pass the pandas DataFrame directly — never pass a dict or str.

    Usage (inside `with st.sidebar:`):
        sidebar_dataset_info(df)
    """
    import pandas as pd

    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        _show(
            '<div style="font-size:0.78rem;color:' + TEXT_MUTED + ';padding:6px 0;">'
            'No dataset loaded yet.</div>'
        )
        return

    total      = len(df)
    n_cols     = len(df.columns)
    mis_pct    = round(df.isnull().sum().sum() / max(df.size, 1) * 100, 1)
    dups       = int(df.duplicated().sum())

    grid = (
        '<div style="display:grid;grid-template-columns:1fr 1fr;gap:7px;margin-bottom:12px;">'
        + _stat_box("Rows",       f"{total:,}")
        + _stat_box("Columns",    str(n_cols))
        + _stat_box("Missing",    f"{mis_pct}%",  GREEN if mis_pct == 0 else AMBER)
        + _stat_box("Duplicates", str(dups),      GREEN if dups == 0 else AMBER)
        + '</div>'
    )

    dist_html = ""
    label_col = next(
        (c for c in df.columns
         if c.lower() in ("class", "label", "sentiment", "category", "target")),
        None
    )
    if label_col:
        dist_html = (
            '<div style="font-size:0.65rem;color:' + TEXT_MUTED + ';'
            'text-transform:uppercase;letter-spacing:0.06em;margin-bottom:9px;">'
            'Class Distribution</div>'
        )
        for lbl, cnt in df[label_col].value_counts().items():
            s     = SENTIMENT_STYLES.get(str(lbl), SENTIMENT_STYLES["neither"])
            pct   = cnt / total * 100
            fname = str(lbl).replace("_", " ").capitalize()
            dist_html += (
                '<div style="margin-bottom:9px;">'
                '<div style="display:flex;justify-content:space-between;margin-bottom:3px;">'
                '<span style="font-size:0.76rem;color:' + TEXT_SEC + ';">' + _e(fname) + '</span>'
                '<span style="font-size:0.68rem;color:' + TEXT_MUTED + ';'
                'font-family:JetBrains Mono,monospace;">'
                + f'{cnt:,} ({pct:.1f}%)' + '</span></div>'
                + _mini_bar(pct, s["fg"])
                + '</div>'
            )

    _show(
        '<div style="background:' + BG_CARD + ';border-radius:10px;padding:14px;'
        'border:1px solid ' + BORDER + ';margin-bottom:10px;">'
        '<div style="font-family:Space Grotesk,sans-serif;font-size:0.85rem;'
        'font-weight:600;color:' + TEXT_PRI + ';margin-bottom:11px;">📊 Dataset</div>'
        + grid + dist_html + '</div>'
    )


def sidebar_model_status(models: dict) -> None:
    """
    Shows trained/not-trained status for each model.
    models = {"Logistic Regression": True, "Random Forest": False}

    Usage (inside `with st.sidebar:`):
        sidebar_model_status(models)
    """
    if not models:
        return

    rows = ""
    for mname, ready in models.items():
        dot   = GREEN if ready else TEXT_MUTED
        label = "Ready" if ready else "Not trained"
        rows += (
            '<div style="display:flex;justify-content:space-between;align-items:center;'
            'padding:7px 0;border-bottom:1px solid ' + BORDER + ';">'
            '<span style="font-size:0.8rem;color:' + TEXT_SEC + ';">' + _e(mname) + '</span>'
            '<span style="display:flex;align-items:center;gap:5px;">'
            '<span style="width:6px;height:6px;border-radius:50%;background:' + dot + ';'
            'display:inline-block;"></span>'
            '<span style="font-size:0.7rem;color:' + dot + ';">' + _e(label) + '</span>'
            '</span></div>'
        )

    _show(
        '<div style="background:' + BG_CARD + ';border-radius:10px;padding:14px;'
        'border:1px solid ' + BORDER + ';margin-bottom:10px;">'
        '<div style="font-family:Space Grotesk,sans-serif;font-size:0.85rem;'
        'font-weight:600;color:' + TEXT_PRI + ';margin-bottom:9px;">🤖 Models</div>'
        + rows + '</div>'
    )


# ══════════════════════════════════════════════════════════════
#  DATA ANALYSIS (main area)
# ══════════════════════════════════════════════════════════════

def render_data_analysis(df) -> None:
    """
    Renders a full data-analysis panel.
    Pass a pandas DataFrame directly.

    Usage:  render_data_analysis(df)
    """
    import pandas as pd

    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        render_empty_state("📂", "No data loaded",
                           "Upload a CSV to see data analysis here.")
        return

    total  = len(df)
    n_cols = len(df.columns)
    mis    = round(df.isnull().sum().sum() / max(df.size, 1) * 100, 1)
    dups   = int(df.duplicated().sum())

    metric_row([
        {"label": "Total Rows",  "value": f"{total:,}",  "icon": "📦", "accent": ACCENT},
        {"label": "Columns",     "value": str(n_cols),   "icon": "🗂️",  "accent": GREEN},
        {"label": "Missing %",   "value": f"{mis}%",     "icon": "❓",  "accent": AMBER if mis > 0 else GREEN},
        {"label": "Duplicates",  "value": str(dups),     "icon": "📋",  "accent": AMBER if dups > 0 else GREEN},
    ])

    # Column detail table
    th = 'padding:9px 11px;font-size:0.68rem;color:' + TEXT_MUTED + ';text-transform:uppercase;letter-spacing:0.05em;font-weight:500;border-bottom:1px solid ' + BORDER + ';'
    header = ''.join(
        '<th style="' + th + '">' + h + '</th>'
        for h in ("Column", "Type", "Unique Values", "Missing")
    )

    body = ""
    for i, col in enumerate(df.columns):
        bg    = BG_AXES if i % 2 == 0 else "transparent"
        dtype = str(df[col].dtype)
        uniq  = df[col].nunique()
        mc    = int(df[col].isnull().sum())
        body += (
            '<tr style="background:' + bg + ';border-bottom:1px solid ' + BORDER + ';">'
            '<td style="padding:9px 11px;color:' + TEXT_PRI + ';font-family:JetBrains Mono,monospace;font-size:0.8rem;">' + _e(col) + '</td>'
            '<td style="padding:9px 11px;color:' + TEXT_SEC + ';font-size:0.78rem;">' + _e(dtype) + '</td>'
            '<td style="padding:9px 11px;color:' + TEXT_SEC + ';font-size:0.78rem;">' + f'{uniq:,}' + '</td>'
            '<td style="padding:9px 11px;font-size:0.78rem;color:' + (RED if mc > 0 else TEXT_MUTED) + ';">' + str(mc) + '</td>'
            '</tr>'
        )

    _show(
        '<div style="background:' + BG_CARD + ';border-radius:12px;padding:20px;'
        'border:1px solid ' + BORDER + ';margin-top:20px;">'
        '<div style="font-family:Space Grotesk,sans-serif;font-size:0.9rem;'
        'font-weight:600;color:' + TEXT_PRI + ';margin-bottom:12px;">🗂️ Column Summary</div>'
        '<div style="overflow-x:auto;">'
        '<table style="width:100%;border-collapse:collapse;text-align:left;">'
        '<thead><tr>' + header + '</tr></thead>'
        '<tbody>' + body + '</tbody>'
        '</table></div></div>'
    )


# ══════════════════════════════════════════════════════════════
#  ML MODEL INSIGHTS
# ══════════════════════════════════════════════════════════════

def render_ml_model_insights(insights: dict) -> None:
    """
    Renders ML model insights as a visual card.
    Never pass raw strings or code — always pass the structured dict.

    insights = {
        "model_name":   "Logistic Regression",
        "accuracy":     0.921,
        "top_features": [("word", 0.88), ...],   # optional
        "confusion":    [[tn, fp], [fn, tp]],     # optional 2×2
    }
    Usage:  render_ml_model_insights(insights)
    """
    name     = _e(insights.get("model_name", "Model"))
    acc      = insights.get("accuracy")
    feats    = insights.get("top_features", [])
    conf     = insights.get("confusion")

    # Accuracy
    acc_html = ""
    if acc is not None:
        c = GREEN if acc >= 0.85 else (AMBER if acc >= 0.70 else RED)
        acc_html = (
            '<div style="display:inline-flex;align-items:center;gap:10px;'
            'background:' + c + '18;border:1px solid ' + c + ';border-radius:8px;'
            'padding:7px 14px;margin-bottom:16px;">'
            '<span style="font-size:0.68rem;color:' + TEXT_MUTED + ';'
            'text-transform:uppercase;letter-spacing:0.05em;">Accuracy</span>'
            '<span style="font-family:Space Grotesk,sans-serif;font-size:1.35rem;'
            'font-weight:700;color:' + c + ';">' + f'{acc * 100:.2f}%' + '</span>'
            '</div>'
        )

    # Top features
    feats_html = ""
    if feats:
        rows = ""
        for feat, score in feats[:10]:
            pct = min(float(score) * 100, 100)
            rows += (
                '<div style="display:flex;align-items:center;gap:9px;margin-bottom:7px;">'
                '<span style="font-family:JetBrains Mono,monospace;font-size:0.74rem;'
                'color:' + TEXT_SEC + ';min-width:105px;flex-shrink:0;">' + _e(str(feat)) + '</span>'
                + _mini_bar(pct, ACCENT)
                + '<span style="font-family:JetBrains Mono,monospace;font-size:0.7rem;'
                'color:' + TEXT_MUTED + ';min-width:36px;text-align:right;">'
                + f'{float(score):.3f}' + '</span></div>'
            )
        feats_html = (
            '<div style="margin-top:14px;">'
            '<div style="font-size:0.65rem;color:' + TEXT_MUTED + ';text-transform:uppercase;'
            'letter-spacing:0.06em;margin-bottom:9px;">Top Predictive Features</div>'
            + rows + '</div>'
        )

    # Confusion matrix
    conf_html = ""
    if conf and len(conf) == 2:
        pred_l   = ["Pred Neg", "Pred Pos"]
        actual_l = ["Actual Neg", "Actual Pos"]
        colors   = [[GREEN, RED], [RED, GREEN]]

        hrow = "<tr><th></th>"
        for pl in pred_l:
            hrow += (
                '<th style="padding:7px;text-align:center;font-size:0.68rem;'
                'color:' + TEXT_MUTED + ';font-weight:500;">' + pl + '</th>'
            )
        hrow += "</tr>"

        drows = ""
        for i, (row, al) in enumerate(zip(conf, actual_l)):
            drows += (
                '<tr><td style="padding:7px;font-size:0.68rem;color:' + TEXT_SEC + ';">'
                + al + '</td>'
            )
            for j, val in enumerate(row):
                clr = colors[i][j]
                drows += (
                    '<td style="padding:9px;text-align:center;background:' + clr + '1A;'
                    'border:1px solid ' + BORDER + ';border-radius:4px;">'
                    '<span style="font-family:Space Grotesk,sans-serif;font-weight:700;'
                    'font-size:0.95rem;color:' + clr + ';">' + str(val) + '</span></td>'
                )
            drows += "</tr>"

        conf_html = (
            '<div style="margin-top:14px;">'
            '<div style="font-size:0.65rem;color:' + TEXT_MUTED + ';text-transform:uppercase;'
            'letter-spacing:0.06em;margin-bottom:9px;">Confusion Matrix</div>'
            '<table style="width:100%;border-collapse:separate;border-spacing:4px;">'
            '<thead>' + hrow + '</thead><tbody>' + drows + '</tbody>'
            '</table></div>'
        )

    _show(
        '<div style="background:' + BG_CARD + ';border-radius:14px;padding:22px;'
        'border:1px solid ' + BORDER + ';margin-bottom:20px;">'
        '<div style="font-family:Space Grotesk,sans-serif;font-size:0.9rem;'
        'font-weight:600;color:' + TEXT_PRI + ';margin-bottom:14px;">'
        '🤖 ' + name + ' Insights</div>'
        + acc_html + feats_html + conf_html
        + '</div>'
    )


# ══════════════════════════════════════════════════════════════
#  EMPTY STATE
# ══════════════════════════════════════════════════════════════

def render_empty_state(icon: str = "🔍",
                        title: str = "Nothing here yet",
                        subtitle: str = "Results will appear here.") -> None:
    """Friendly empty-state placeholder."""
    _show(
        '<div style="display:flex;flex-direction:column;align-items:center;'
        'justify-content:center;padding:52px 20px;text-align:center;">'
        '<div style="font-size:2.5rem;margin-bottom:12px;">' + icon + '</div>'
        '<div style="font-family:Space Grotesk,sans-serif;font-size:0.95rem;'
        'font-weight:600;color:' + TEXT_PRI + ';margin-bottom:6px;">' + _e(title) + '</div>'
        '<div style="font-size:0.83rem;color:' + TEXT_MUTED + ';'
        'max-width:290px;line-height:1.6;">' + _e(subtitle) + '</div>'
        '</div>'
    )
