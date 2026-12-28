import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from pathlib import Path
import os

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Training Dashboard | Brain MRI AI",
    page_icon="📊",
    layout="wide"
)

# =====================================================
# 2. CUSTOM CSS
# =====================================================

st.markdown("""
<style>

/* =====================================
   BUTTON HOVER EFFECT
===================================== */

.stButton > button {
    background-color: #102A56 !important;
    color: #FFFFFF !important;

    border: 1px solid #38BDF8 !important;
    border-radius: 10px !important;

    padding: 10px 22px !important;

    font-weight: 600 !important;

    transition: all 0.25s ease-in-out !important;

    box-shadow: 0 2px 8px rgba(0,0,0,0.2);
}

/* Mouse hover */

.stButton > button:hover {
    background-color: #0E7490 !important;

    color: #FFFFFF !important;

    border: 1px solid #38BDF8 !important;

    transform: translateY(-2px);

    box-shadow: 0 5px 15px rgba(56,189,248,0.25);
}

/* Mouse click */

.stButton > button:active {
    background-color: #164E63 !important;

    transform: translateY(0px);

    box-shadow: none !important;
}

/* Keyboard focus */

.stButton > button:focus-visible {
    outline: 2px solid #38BDF8 !important;
    outline-offset: 3px !important;
}

/* Disabled button */

.stButton > button:disabled {
    background-color: #334155 !important;
    color: #94A3B8 !important;
    border-color: #475569 !important;
    transform: none !important;
    box-shadow: none !important;
}

/* FORCE DARK NAVY STREAMLIT HEADER */

header[data-testid="stHeader"] {
    background: #8794AA !important;
    background-color: #8794AA !important;
    border-bottom: 1px solid #1E40AF !important;
}

/* Toolbar */
header[data-testid="stHeader"] [data-testid="stToolbar"] {
    background: #102A56 !important;
}

/* Header buttons */
header[data-testid="stHeader"] button {
    color: #FFFFFF !important;
}

/* Decoration */
[data-testid="stDecoration"] {
    background: #102A56 !important;
}

/* Streamlit Toolbar */

[data-testid="stToolbar"] {
    background-color: #8fb1ea !important;
}

/* Header buttons and icons */

header[data-testid="stHeader"] button {
    color: #FFFFFF !important;
}

/* Header decoration */

[data-testid="stDecoration"] {
    background: #8fb1ea !important;
}

.stApp {
    background-color: #0B1120;
    color: #E2E8F0;
}

[data-testid="stSidebar"] {
    background-color: #111827;
}

[data-testid="stSidebar"] * {
    color: #E2E8F0;
}

h1, h2, h3 {
    color: #F1F5F9;
}

.section-title {
    color: #38BDF8;
    font-size: 23px;
    font-weight: 700;
}

[data-testid="stMetricValue"] {
    color: #38BDF8;
}

[data-testid="stMetricLabel"] {
    color: #CBD5E1;
}

[data-testid="stSidebar"] .stButton > button {

    width: 100%;

    background-color: #172033 !important;

    color: #E2E8F0 !important;

    border: 1px solid #263449 !important;

    border-radius: 10px !important;

    padding: 12px 14px !important;

    font-size: 15px !important;

    font-weight: 600 !important;

    text-align: left !important;

    transition: all 0.25s ease-in-out !important;
}

/* Hover */

[data-testid="stSidebar"] .stButton > button:hover {

    background-color: #164E63 !important;

    border-color: #38BDF8 !important;

    color: #FFFFFF !important;

    transform: translateX(4px);

    box-shadow: 0 4px 12px rgba(56,189,248,0.20);
}

/* Click */

[data-testid="stSidebar"] .stButton > button:active {

    background-color: #0E7490 !important;

    transform: translateX(2px);
}

/* Hide default Streamlit multipage navigation */

[data-testid="stSidebarNav"] {
    display: none !important;
}

</style>
""", unsafe_allow_html=True)

st.markdown("""<style>

/* =========================================================
   HIGH-CONTRAST ACCESSIBILITY OVERRIDES
   ========================================================= */
:root {
    --app-bg: #0B1120;
    --panel-bg: #111C2E;
    --text-main: #F8FAFC;
    --text-muted: #D5E1F0;
    --accent: #67E8F9;
    --button-bg: #174A7E;
    --button-hover: #00A6C7;
    --button-text-hover: #031522;
}

/* Main text */
.stApp, .stApp p, .stApp li, .stApp label,
.stApp [data-testid="stMarkdownContainer"],
.stApp [data-testid="stMarkdownContainer"] p,
.stApp [data-testid="stMarkdownContainer"] li,
.stApp [data-testid="stCaptionContainer"],
.stApp .stCaption,
.stApp small {
    color: var(--text-main) !important;
}

/* Secondary text remains muted but readable */
.stApp [data-testid="stCaptionContainer"],
.stApp .stCaption,
.stApp small,
.stApp [data-testid="stWidgetLabel"] {
    color: var(--text-muted) !important;
}

.stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp h5, .stApp h6 {
    color: #FFFFFF !important;
    font-weight: 700 !important;
}

.stApp a {
    color: #7DD3FC !important;
    text-decoration: underline;
}

/* Sidebar text */
[data-testid="stSidebar"],
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
    color: #F8FAFC !important;
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
    color: #D5E1F0 !important;
}

/* Buttons: strong contrast in normal, hover, focus and active states */
.stApp .stButton > button,
.stApp .stDownloadButton > button,
.stApp button[kind="primary"],
.stApp button[kind="secondary"] {
    background: #174A7E !important;
    color: #FFFFFF !important;
    border: 2px solid #67E8F9 !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    opacity: 1 !important;
    text-shadow: none !important;
    transition: background-color .18s ease, color .18s ease,
                border-color .18s ease, transform .18s ease,
                box-shadow .18s ease !important;
}

.stApp .stButton > button *,
.stApp .stDownloadButton > button *,
.stApp button[kind="primary"] *,
.stApp button[kind="secondary"] * {
    color: inherit !important;
}

.stApp .stButton > button:hover,
.stApp .stDownloadButton > button:hover,
.stApp button[kind="primary"]:hover,
.stApp button[kind="secondary"]:hover {
    background: #00A6C7 !important;
    color: #031522 !important;
    border: 2px solid #FFFFFF !important;
    box-shadow: 0 0 0 2px rgba(103,232,249,.28),
                0 6px 18px rgba(0,166,199,.35) !important;
    transform: translateY(-2px);
}

.stApp .stButton > button:hover *,
.stApp .stDownloadButton > button:hover *,
.stApp button[kind="primary"]:hover *,
.stApp button[kind="secondary"]:hover * {
    color: #031522 !important;
}

.stApp .stButton > button:active,
.stApp .stDownloadButton > button:active,
.stApp button[kind="primary"]:active,
.stApp button[kind="secondary"]:active {
    background: #075985 !important;
    color: #FFFFFF !important;
    border-color: #FFFFFF !important;
    transform: translateY(0);
}

.stApp .stButton > button:focus-visible,
.stApp .stDownloadButton > button:focus-visible {
    outline: 3px solid #FDE047 !important;
    outline-offset: 3px !important;
}

.stApp .stButton > button:disabled,
.stApp .stDownloadButton > button:disabled {
    background: #334155 !important;
    color: #E2E8F0 !important;
    border-color: #64748B !important;
    opacity: 1 !important;
    transform: none !important;
}

/* Sidebar navigation buttons use the same contrast standard */
[data-testid="stSidebar"] .stButton > button {
    background: #172D49 !important;
    color: #FFFFFF !important;
    border: 2px solid #527A9F !important;
}
[data-testid="stSidebar"] .stButton > button:hover {
    background: #00A6C7 !important;
    color: #031522 !important;
    border-color: #FFFFFF !important;
}
[data-testid="stSidebar"] .stButton > button:hover * {
    color: #031522 !important;
}

/* Inputs, select boxes and uploader surfaces */
.stApp input, .stApp textarea,
.stApp [data-baseweb="select"] > div,
.stApp [data-testid="stFileUploader"] section {
    color: #FFFFFF !important;
    border-color: #64748B !important;
}
.stApp input::placeholder,
.stApp textarea::placeholder {
    color: #CBD5E1 !important;
    opacity: 1 !important;
}

/* Metrics and informational surfaces */
[data-testid="stMetricLabel"] { color: #D5E1F0 !important; }
[data-testid="stMetricValue"] { color: #67E8F9 !important; }
[data-testid="stAlert"] p { color: #F8FAFC !important; }
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p { color: #F8FAFC !important; }

</style>""", unsafe_allow_html=True)


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

with st.sidebar:

    st.title("🧠 Brain MRI AI")

    st.caption("Medical Imaging Research Platform")

    st.divider()

    st.markdown("### Navigation")

    # Project Overview
    if st.button(
        "🏠  Project Overview",
        key="nav_overview",
        use_container_width=True
    ):
        st.switch_page("app.py")

    # Training Results
    if st.button(
        "📊  Training Results",
        key="nav_training",
        use_container_width=True
    ):
        st.switch_page("pages/training_result.py")

    # MRI Prediction
    if st.button(
        "🔬  MRI Prediction",
        key="nav_prediction",
        use_container_width=True
    ):
        st.switch_page("pages/mri_prediction.py")

    st.divider()

    st.caption("Research Project | BraTS 2021")
    st.caption("Model: 2D U-Net")

# =====================================================
# 4. FIND PROJECT FILES
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def find_training_history():

    matches = list(
        PROJECT_ROOT.rglob("training_history.csv")
    )

    if not matches:
        return None

    # Prefer the training history inside model/result
    for path in matches:

        if (
            path.parent.name.lower() == "result"
            and path.parent.parent.name.lower() == "model"
        ):
            return path

    return matches[0]


HISTORY_PATH = find_training_history()

# =====================================================
# 5. LOAD TRAINING DATA
# =====================================================

@st.cache_data(ttl=10)
def load_training_history(path):

    df = pd.read_csv(path)

    required_columns = [
        "epoch",
        "train_loss",
        "train_dice",
        "validation_loss",
        "validation_dice",
        "epoch_time_seconds"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    for col in required_columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    df = df.dropna(
        subset=required_columns
    )

    df = df.sort_values("epoch")

    return df


# =====================================================
# 6. PAGE HEADER
# =====================================================

st.title("📊 Training Dashboard")

st.caption(
    "Deep Learning Training Analytics | "
    "BraTS 2021 | 2D U-Net"
)

st.divider()

# =====================================================
# 7. CHECK DATA
# =====================================================

if st.button("🔄 Refresh Training Data"):

    st.cache_data.clear()

    st.rerun()


if HISTORY_PATH is None:

    st.error(
        "Cannot find training_history.csv. "
        "Please check your project directory."
    )

    st.stop()


try:

    df = load_training_history(
        str(HISTORY_PATH)
    )

except Exception as e:

    st.error(f"Cannot load training history: {e}")

    st.stop()


if df.empty:

    st.warning("Training history is empty.")

    st.stop()


# =====================================================
# 8. TRAINING SUMMARY
# =====================================================

latest = df.iloc[-1]

best_dice_row = df.loc[
    df["validation_dice"].idxmax()
]

best_loss_row = df.loc[
    df["validation_loss"].idxmin()
]

total_epochs = len(df)

best_dice = best_dice_row["validation_dice"]

best_loss = best_loss_row["validation_loss"]

latest_epoch = int(latest["epoch"])

# =====================================================
# 9. SUMMARY CARDS
# =====================================================

st.markdown(
    '<p class="section-title">Training Summary</p>',
    unsafe_allow_html=True
)

c1, c2, c3, c4 = st.columns(4)

with c1:

    st.metric(
        "Completed Epochs",
        f"{total_epochs}"
    )

with c2:

    st.metric(
        "Best Validation Dice",
        f"{best_dice:.4f}",
        help=f"Achieved at epoch {int(best_dice_row['epoch'])}"
    )

with c3:

    st.metric(
        "Best Validation Loss",
        f"{best_loss:.4f}",
        help=f"Achieved at epoch {int(best_loss_row['epoch'])}"
    )

with c4:

    st.metric(
        "Latest Training Loss",
        f"{latest['train_loss']:.4f}"
    )


st.divider()

# =====================================================
# 10. LOSS CURVE
# =====================================================

st.markdown(
    '<p class="section-title">Loss Performance</p>',
    unsafe_allow_html=True
)

fig_loss = go.Figure()

fig_loss.add_trace(
    go.Scatter(
        x=df["epoch"],
        y=df["train_loss"],
        mode="lines+markers",
        name="Training Loss",
        line=dict(
            color="#38BDF8",
            width=3
        )
    )
)

fig_loss.add_trace(
    go.Scatter(
        x=df["epoch"],
        y=df["validation_loss"],
        mode="lines+markers",
        name="Validation Loss",
        line=dict(
            color="#F59E0B",
            width=3
        )
    )
)

fig_loss.update_layout(
    template="plotly_dark",
    title="Training vs Validation Loss",
    xaxis_title="Epoch",
    yaxis_title="Loss",
    height=420,
    paper_bgcolor="#0B1120",
    plot_bgcolor="#111827",
    font=dict(color="#E2E8F0"),
    hovermode="x unified"
)

st.plotly_chart(
    fig_loss,
    use_container_width=True
)

st.divider()

# =====================================================
# 11. DICE CURVE
# =====================================================

st.markdown(
    '<p class="section-title">Dice Performance</p>',
    unsafe_allow_html=True
)

fig_dice = go.Figure()

fig_dice.add_trace(
    go.Scatter(
        x=df["epoch"],
        y=df["train_dice"],
        mode="lines+markers",
        name="Training Dice",
        line=dict(
            color="#22C55E",
            width=3
        )
    )
)

fig_dice.add_trace(
    go.Scatter(
        x=df["epoch"],
        y=df["validation_dice"],
        mode="lines+markers",
        name="Validation Dice",
        line=dict(
            color="#A78BFA",
            width=3
        )
    )
)

fig_dice.update_layout(
    template="plotly_dark",
    title="Training vs Validation Dice",
    xaxis_title="Epoch",
    yaxis_title="Dice Score",
    yaxis=dict(
        range=[0, 1]
    ),
    height=420,
    paper_bgcolor="#0B1120",
    plot_bgcolor="#111827",
    font=dict(color="#E2E8F0"),
    hovermode="x unified"
)

st.plotly_chart(
    fig_dice,
    use_container_width=True
)

st.divider()

# =====================================================
# 12. TRAINING TIME
# =====================================================

st.markdown(
    '<p class="section-title">Training Duration</p>',
    unsafe_allow_html=True
)

df["epoch_time_minutes"] = (
    df["epoch_time_seconds"] / 60
)

fig_time = go.Figure()

fig_time.add_trace(
    go.Bar(
        x=df["epoch"],
        y=df["epoch_time_minutes"],
        name="Epoch Duration",
        marker_color="#38BDF8"
    )
)

fig_time.update_layout(
    template="plotly_dark",
    title="Training Time per Epoch",
    xaxis_title="Epoch",
    yaxis_title="Time (minutes)",
    height=350,
    paper_bgcolor="#0B1120",
    plot_bgcolor="#111827"
)

st.plotly_chart(
    fig_time,
    use_container_width=True
)

# =====================================================
# 13. CHECKPOINT INFORMATION
# =====================================================

st.divider()

st.markdown(
    '<p class="section-title">Model Checkpoints</p>',
    unsafe_allow_html=True
)

model_dir = HISTORY_PATH.parent.parent

checkpoint_dir = model_dir / "check point"

best_checkpoint = (
    checkpoint_dir / "best_model.pth"
)

last_checkpoint = (
    checkpoint_dir / "last_checkpoint.pth"
)

col1, col2 = st.columns(2)

with col1:

    st.subheader("🏆 Best Model")

    if best_checkpoint.exists():

        st.success("Checkpoint available")

        st.write(
            f"File size: "
            f"{best_checkpoint.stat().st_size / (1024**2):.2f} MB"
        )

        st.write(
            f"Location: `{best_checkpoint}`"
        )

    else:

        st.warning("Best checkpoint not found")


with col2:

    st.subheader("💾 Last Checkpoint")

    if last_checkpoint.exists():

        st.success("Checkpoint available")

        st.write(
            f"File size: "
            f"{last_checkpoint.stat().st_size / (1024**2):.2f} MB"
        )

        st.write(
            f"Location: `{last_checkpoint}`"
        )

    else:

        st.warning("Last checkpoint not found")


# =====================================================
# 14. TRAINING HISTORY TABLE
# =====================================================

st.divider()

st.markdown(
    '<p class="section-title">Training History</p>',
    unsafe_allow_html=True
)

display_df = df[
    [
        "epoch",
        "train_loss",
        "train_dice",
        "validation_loss",
        "validation_dice",
        "epoch_time_minutes"
    ]
].copy()

display_df.columns = [
    "Epoch",
    "Train Loss",
    "Train Dice",
    "Validation Loss",
    "Validation Dice",
    "Time (minutes)"
]

st.dataframe(
    display_df.round(4),
    use_container_width=True,
    hide_index=True
)


# =====================================================
# 15. DOWNLOAD CSV
# =====================================================

st.download_button(
    label="⬇️ Download Training History",
    data=df.to_csv(index=False).encode("utf-8"),
    file_name="training_history.csv",
    mime="text/csv"
)

# =====================================================
# 16. FOOTER
# =====================================================

st.divider()

st.caption(
    "Brain MRI AI Research Platform | "
    "Training Analytics | 2D U-Net"
)

# ==========================================
# FORCE DARK NAVY HEADER
# ==========================================

st.markdown("""
<style>

/* Streamlit header - old and new versions */
header[data-testid="stHeader"],
[data-testid="stHeader"],
.stAppHeader {
    background: #102A56 !important;
    background-color: #102A56 !important;
    border-bottom: 1px solid #1E40AF !important;
    box-shadow: none !important;
}

/* Toolbar */
[data-testid="stToolbar"] {
    background: #102A56 !important;
    background-color: #102A56 !important;
}

/* Header controls */
header[data-testid="stHeader"] button,
.stAppHeader button {
    color: #FFFFFF !important;
}

/* Header decoration */
[data-testid="stDecoration"] {
    background: #102A56 !important;
}

</style>
""", unsafe_allow_html=True)