"""
SentimentScope UI Components Factory
Separates all HTML/CSS styling logic from the Streamlit frontend script.
"""

import os
import streamlit as st

# ===================================================================
#  CONSTANTS (Theme Colors)
# ===================================================================
BG_MAIN     = "#0A0E1A"
BG_CARD     = "#111827"
BG_CARD2    = "#1A2235"
BORDER      = "#1F2D45"
ACCENT      = "#4F8EF7"
ACCENT_HOVER = "#3A7AE4"
GREEN       = "#10B981"
RED         = "#EF4444"
AMBER       = "#F59E0B"
TEXT_PRI    = "#F1F5F9"
TEXT_SEC    = "#94A3B8"
TEXT_MUTED  = "#475569"
BG_AXES     = "#0F172A"
GRID_CLR    = "#1E293B"
BAR_PALETTE = [ACCENT, GREEN, RED, AMBER]
SIDEBAR_BG  = "#0D1321"

# FIX 3: Keys now match the actual Twitter dataset labels
# (hate_speech / offensive / neither) instead of positive/negative/neutral
SENTIMENT_STYLES = {
    "hate_speech": {"bg": "#450A0A", "fg": RED,   "icon": "🚨", "border": RED},
    "offensive":   {"bg": "#451A03", "fg": AMBER,  "icon": "⚠️", "border": AMBER},
    "neither":     {"bg": "#064E3B", "fg": GREEN,  "icon": "✅", "border": GREEN},
}

# ===================================================================
#  GLOBAL CSS INJECTION
# ===================================================================
def inject_global_css():
    # FIX 5: Guard __file__ so it works both as a module and interactively
    try:
        base_dir = os.path.dirname(os.path.abspath(__file__))
    except NameError:
        base_dir = os.getcwd()

    css_path = os.path.join(base_dir, "style.css")
    if os.path.exists(css_path):
        with open(css_path, "r", encoding="utf-8") as f:
            css_content = f.read()
        st.markdown(f"<style>{css_content}</style>", unsafe_allow_html=True)
    else:
        st.warning("⚠️ style.css not found — default Streamlit styles will apply.")

    # ── SIDEBAR TOGGLE FIX ─────────────────────────
    st.markdown("""
        <style>
            /* Only style the collapsed toggle to make it visible */
            button[data-testid="collapsedControl"] {
                display: flex !important;
                visibility: visible !important;
                color: #EF4444 !important;
                z-index: 999999 !important;
                background: #111827 !important;
                border: 1px solid #1F2D45 !important;
                border-radius: 5px !important;
                padding: 5px !important;
            }
            button[data-testid="collapsedControl"]:hover {
                background: #EF4444 !important;
                color: white !important;
            }
            /* Ensure the close button inside the sidebar looks normal without duplicate layers */
            div[data-testid="stSidebarCollapseControl"] {
                z-index: 99 !important;
            }
        </style>
    """, unsafe_allow_html=True)

# ===================================================================
#  HTML COMPONENT FACTORIES
# ===================================================================

def render_header(trained: bool) -> str:
    status_color = GREEN if trained else AMBER
    status_text  = "● Models Ready" if trained else "● Awaiting Training"
    # FIX 2: All multi-word font-family names wrapped in single quotes
    return f"""
    <div style="display:flex;align-items:center;justify-content:space-between;
         padding:8px 0 4px 0;">
        <div>
            <span style="font-family:'Space Grotesk',sans-serif;font-weight:700;
                  font-size:2.2rem;color:{TEXT_PRI};letter-spacing:-0.02em;">
                🔮 SentimentScope
            </span>
            <br/>
            <span style="font-family:'DM Sans',sans-serif;font-size:0.95rem;
                  color:{TEXT_SEC};">
                Social Media Intelligence Dashboard
            </span>
        </div>
        <div style="display:flex;align-items:center;gap:8px;
             background:{BG_CARD};border:1px solid {BORDER};
             border-radius:24px;padding:6px 18px;">
            <span style="color:{status_color};font-family:'DM Sans',sans-serif;
                  font-size:0.82rem;font-weight:500;">
                {status_text}
            </span>
        </div>
    </div>
    <div style="height:3px;border-radius:2px;margin:8px 0 28px 0;
         background:linear-gradient(90deg,{ACCENT},{GREEN},{AMBER},{RED},{ACCENT});
         background-size:300% 100%;
         animation:gradLine 3s linear infinite;"></div>
    """


def metric_card(label: str, value: str, accent: str = ACCENT, icon: str = "📊") -> str:
    # FIX 2: Font families quoted
    return f"""
    <div style="background:linear-gradient(135deg,{BG_CARD},{BG_CARD2});
         border-radius:14px;padding:20px 22px;border-top:3px solid {accent};
         box-shadow:0 4px 24px rgba(0,0,0,0.4);
         transition:all 0.2s ease;min-height:110px;">
        <div style="display:flex;align-items:center;justify-content:space-between;">
            <div>
                <span style="font-family:'DM Sans',sans-serif;font-size:0.78rem;
                      font-weight:500;letter-spacing:0.04em;text-transform:uppercase;
                      color:{TEXT_MUTED};">{label}</span>
                <div style="font-family:'Space Grotesk',sans-serif;font-weight:700;
                     font-size:2rem;color:{TEXT_PRI};margin-top:4px;">{value}</div>
            </div>
            <span style="font-size:1.8rem;">{icon}</span>
        </div>
    </div>
    """


def sentiment_badge(sentiment: str, large: bool = True) -> str:
    # FIX 3 + FIX 7: fallback key is now 'neither' to match dataset labels
    s    = SENTIMENT_STYLES.get(sentiment, SENTIMENT_STYLES["neither"])
    size = "48px" if large else "30px"
    font = "1.1rem" if large else "0.82rem"

    # FIX 1: Extract dict values into local variables to avoid
    # double-quote conflicts inside the f-string
    bg     = s["bg"]
    border = s["border"]
    fg     = s["fg"]
    icon   = s["icon"]

    # FIX 2: Font family quoted
    return f"""
    <div style="display:inline-flex;align-items:center;justify-content:center;
         height:{size};padding:0 28px;border-radius:24px;
         background:{bg};border:1px solid {border};
         animation:fadeSlideUp 0.4s ease;margin:4px 0;">
        <span style="font-family:'Space Grotesk',sans-serif;font-weight:700;
              font-size:{font};color:{fg};text-transform:uppercase;
              letter-spacing:0.04em;">
            {icon} {sentiment}
        </span>
    </div>
    """


def section_label(text: str) -> str:
    # FIX 2: Font family quoted
    return f"""
    <div style="font-family:'DM Sans',sans-serif;font-size:0.78rem;font-weight:500;
         letter-spacing:0.04em;text-transform:uppercase;color:{TEXT_MUTED};
         margin:16px 0 8px 0;">{text}</div>
    """


def section_header(text: str) -> str:
    # FIX 2: Font family quoted
    return f"""
    <div style="font-family:'Space Grotesk',sans-serif;font-size:1.15rem;
         font-weight:600;color:{TEXT_PRI};margin:18px 0 12px 0;">{text}</div>
    """


def result_card(sentiment: str, cleaned_text: str, model_name: str) -> str:
    # FIX 3 + FIX 7: fallback key updated to 'neither'
    s_style = SENTIMENT_STYLES.get(sentiment, SENTIMENT_STYLES["neither"])

    # FIX 1: Extract all dict values into locals to avoid
    # double-quote conflicts inside the f-string
    s_bg     = s_style["bg"]
    s_border = s_style["border"]
    s_fg     = s_style["fg"]
    s_icon   = s_style["icon"]

    # FIX 2: All multi-word font families quoted + fallbacks added
    # FIX 4: Removed opacity:0 from the pulse ring wrapper div —
    #         the @keyframes animation itself controls opacity,
    #         so setting it to 0 statically hid the animation entirely
    return f"""
    <div style="background:{BG_CARD};border-radius:14px;padding:28px;
         border:1px solid {BORDER};box-shadow:0 4px 24px rgba(0,0,0,0.4);
         text-align:center;">
        <div style="font-family:'DM Sans',sans-serif;font-size:0.78rem;
             font-weight:500;letter-spacing:0.04em;text-transform:uppercase;
             color:{TEXT_MUTED};margin-bottom:12px;">RESULT</div>
        <div style="position:relative;display:inline-block;padding:20px;">
            <div style="position:absolute;top:50%;left:50%;
                 width:60px;height:60px;border-radius:50%;
                 transform:translate(-50%,-50%);
                 border:2px solid {s_border};
                 animation:pulseRing 1.5s ease-out infinite;"></div>
            <div style="display:inline-flex;align-items:center;
                 justify-content:center;height:48px;padding:0 28px;
                 border-radius:24px;background:{s_bg};
                 border:1px solid {s_border};
                 animation:fadeSlideUp 0.4s ease;margin:0;">
                <span style="font-family:'Space Grotesk',sans-serif;font-weight:700;
                      font-size:1.1rem;color:{s_fg};text-transform:uppercase;
                      letter-spacing:0.04em;">
                    {s_icon} {sentiment}
                </span>
            </div>
        </div>
        <div style="margin-top:18px;text-align:left;">
            <div style="font-family:'DM Sans',sans-serif;font-size:0.78rem;
                 color:{TEXT_MUTED};text-transform:uppercase;
                 letter-spacing:0.04em;margin-bottom:4px;">
                Cleaned Text
            </div>
            <div style="font-family:'JetBrains Mono',monospace;font-size:0.82rem;
                 color:{TEXT_SEC};background:{BG_AXES};padding:14px;
                 border-radius:8px;word-break:break-word;
                 border:1px solid {BORDER};">
                {cleaned_text}
            </div>
            <div style="font-family:'DM Sans',sans-serif;font-size:0.78rem;
                 color:{TEXT_MUTED};margin-top:12px;">
                Model:
                <span style="color:{ACCENT};font-weight:600;">{model_name}</span>
            </div>
        </div>
    </div>
    """


def classification_report_styled(name: str, report_str: str) -> str:
    """Parses sklearn classification_report and renders a premium HTML table."""
    lines = [l for l in report_str.split("\n") if l.strip()]
    if not lines:
        return ""

    headers = ["Class", "Precision", "Recall", "F1-Score", "Support"]
    rows = []

    # Skip header line, then parse classes
    for line in lines[1:]:
        parts = line.split()
        if not parts:
            continue
        # Stop at aggregates (accuracy, macro avg, weighted avg)
        if parts[0] in ("accuracy", "macro", "weighted"):
            break
        
        # Class name can sometimes be multiple words if not careful, 
        # but here we know they are 'hate_speech', etc.
        if len(parts) >= 5:
            rows.append({
                "class": parts[0],
                "p": float(parts[1]),
                "r": float(parts[2]),
                "f1": float(parts[3]),
                "sup": parts[4]
            })

    table_rows = ""
    for idx, r in enumerate(rows):
        s_style = SENTIMENT_STYLES.get(r["class"], SENTIMENT_STYLES["neither"])
        bg = BG_AXES if idx % 2 == 0 else "transparent"
        
        # Simple progress bar for F1 score
        f1_pct = r["f1"] * 100
        bar_html = f"""
        <div style="width:100%;height:4px;background:{BORDER};border-radius:2px;margin-top:4px;">
            <div style="width:{f1_pct}%;height:100%;background:{s_style['fg']};border-radius:2px;"></div>
        </div>
        """

        table_rows += f"""
        <tr style="background:{bg};">
            <td style="padding:12px 14px;color:{TEXT_PRI};font-weight:600;font-family:'Space Grotesk';">
                {r["class"].replace("_", " ").capitalize()}
            </td>
            <td style="padding:12px 14px;color:{TEXT_SEC};font-family:'JetBrains Mono';">{r["p"]:.3f}</td>
            <td style="padding:12px 14px;color:{TEXT_SEC};font-family:'JetBrains Mono';">{r["r"]:.3f}</td>
            <td style="padding:12px 14px;font-family:'JetBrains Mono';">
                <span style="color:{s_style['fg']};font-weight:700;">{r["f1"]:.3f}</span>
                {bar_html}
            </td>
            <td style="padding:12px 14px;color:{TEXT_MUTED};font-family:'JetBrains Mono';">{r["sup"]}</td>
        </tr>
        """

    return f"""
    <div style="background:{BG_CARD};border-radius:14px;padding:24px;
         border:1px solid {BORDER};margin-bottom:24px;
         box-shadow:0 8px 32px rgba(0,0,0,0.4);overflow:hidden;">
        <div style="font-family:'Space Grotesk';font-size:1rem;font-weight:600;
             color:{ACCENT};margin-bottom:16px;display:flex;align-items:center;gap:10px;">
             <span style="font-size:1.2rem;">📋</span> {name} Analysis
        </div>
        <div style="overflow-x:auto;">
            <table style="width:100%;border-collapse:collapse;text-align:left;">
                <thead>
                    <tr style="border-bottom:1px solid {BORDER};">
                        {" ".join([f'<th style="padding:12px 14px;font-family:\'DM Sans\';font-size:0.75rem;color:{TEXT_MUTED};text-transform:uppercase;letter-spacing:0.04em;">{h}</th>' for h in headers])}
                    </tr>
                </thead>
                <tbody>
                    {table_rows}
                </tbody>
            </table>
        </div>
    </div>
    """


def render_batch_results(batch_results: list) -> str:
    """Renders the batch analysis results as a beautiful scrollable list of cards."""
    if not batch_results:
        return ""
    
    cards_html = ""
    for idx, r in enumerate(batch_results):
        s_style = SENTIMENT_STYLES.get(r["sentiment"], SENTIMENT_STYLES["neither"])
        cards_html += f"""
        <div style="background:{BG_CARD2 if idx % 2 == 0 else BG_CARD};
             padding:18px 24px;border-radius:12px;margin-bottom:12px;
             border:1px solid {BORDER};display:flex;align-items:flex-start;gap:20px;
             animation:fadeSlideUp 0.4s ease backwards;
             animation-delay:{min(idx * 0.05, 1.0)}s;">
            <div style="flex-shrink:0;">
                {sentiment_badge(r["sentiment"], large=False)}
            </div>
            <div style="flex:1;">
                <div style="font-family:'DM Sans';font-size:0.92rem;color:{TEXT_PRI};
                     line-height:1.5;margin-bottom:8px;">
                    {r["text"]}
                </div>
                <div style="font-family:'JetBrains Mono';font-size:0.72rem;color:{TEXT_MUTED};">
                    PREPROCESSED: {r["cleaned_text"][:80]}...
                </div>
            </div>
        </div>
        """
    
    return f"""
    <div style="max-height:600px;overflow-y:auto;padding-right:8px;margin-top:16px;" id="batch-results-scroll">
        {cards_html}
    </div>
    """