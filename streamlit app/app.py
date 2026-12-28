import textwrap
import streamlit as st

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Brain MRI AI Research",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>


/* =========================================
   HIGH CONTRAST - SELECTBOX
========================================= */

/* Selectbox background */
div[data-baseweb="select"] > div {
    background-color: #172A43 !important;
    border: 1.5px solid #7DD3FC !important;
    border-radius: 9px !important;
}

/* Selected patient text */
div[data-baseweb="select"] input,
div[data-baseweb="select"] div,
div[data-baseweb="select"] span {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

/* Dropdown arrow */
div[data-baseweb="select"] svg {
    fill: #FFFFFF !important;
    color: #FFFFFF !important;
}

/* Hover selectbox */
div[data-baseweb="select"] > div:hover {
    background-color: #203D60 !important;
    border-color: #BAE6FD !important;
}

/* Dropdown menu */
div[data-baseweb="popover"],
div[data-baseweb="menu"],
ul[role="listbox"] {
    background-color: #142238 !important;
    border: 1px solid #7DD3FC !important;
}

/* Dropdown options */
li[role="option"],
div[role="option"] {
    background-color: #142238 !important;
    color: #FFFFFF !important;
}

/* Option text */
li[role="option"] *,
div[role="option"] * {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

/* Hover option */
li[role="option"]:hover,
div[role="option"]:hover,
li[aria-selected="true"],
div[aria-selected="true"] {
    background-color: #075985 !important;
    color: #FFFFFF !important;
}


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
    background: #FFFFFF !important;
    background-color: #FFFFFF !important;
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

# ==========================================
# HERO SECTION
# ==========================================

hero_html = """
<div class="hero">
    <h1>Brain Tumor Segmentation</h1>

    <p>
        Deep Learning-based Brain MRI Segmentation
        using a 2D U-Net Architecture.
    </p>

    <p>
        Dataset: BraTS 2021 |
        Framework: PyTorch |
        Interface: Streamlit
    </p>
</div>
"""

st.html(hero_html)

# ==========================================
# PROJECT OVERVIEW
# ==========================================

st.markdown(
    '<p class="section-title">Project Overview</p>',
    unsafe_allow_html=True
)

st.write("""
Brain tumor segmentation is an important task in
medical image analysis.

This project develops a deep learning pipeline
to automatically identify tumor regions from
multi-modal brain MRI scans.

The proposed system uses a 2D U-Net architecture
trained on the BraTS 2021 dataset.
""")

# ==========================================
# PROJECT INFORMATION
# ==========================================

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Dataset", "BraTS 2021")

with col2:
    st.metric("Architecture", "2D U-Net")

with col3:
    st.metric("Input Modalities", "4")

with col4:
    st.metric("Output Classes", "2")

st.divider()

# ==========================================
# METHODOLOGY
# ==========================================

st.markdown(
    '<p class="section-title">Research Methodology</p>',
    unsafe_allow_html=True
)

# ==========================================
# METHODOLOGY CARDS
# ==========================================

steps = [
    ("01", "MRI Dataset",
     "T1, T1Gd, T2 and FLAIR"),

    ("02", "Preprocessing",
     "Normalization and data preparation"),

    ("03", "2D Slice Extraction",
     "Convert 3D MRI volumes into 2D samples"),

    ("04", "Model Training",
     "Train the 2D U-Net model"),

    ("05", "Segmentation",
     "Predict binary tumor masks"),

    ("06", "Evaluation",
     "Analyze segmentation performance")
]

for i in range(0, 6, 3):

    cols = st.columns(3)

    for j, col in enumerate(cols):

        number, title, description = steps[i + j]

        card_html = f"""
        <div class="metric-card">
            <h2>{number}</h2>
            <h4>{title}</h4>
            <p>{description}</p>
        </div>
        """

        with col:
            st.html(card_html)

# ==========================================
# MODEL INFORMATION
# ==========================================

st.divider()

st.markdown(
    '<p class="section-title">Model Architecture</p>',
    unsafe_allow_html=True
)

col1, col2 = st.columns([1, 1])

with col1:

    st.markdown("### 2D U-Net")

    st.write("""
    The model follows an encoder-decoder architecture.

    **Encoder**
    - Feature extraction
    - Downsampling
    - Convolutional blocks

    **Bottleneck**
    - High-level feature representation

    **Decoder**
    - Upsampling
    - Skip connections
    - Binary segmentation output
    """)

with col2:

    st.markdown("### Model Configuration")

    st.code("""
Input channels: 4
Output channels: 1
Base channels: 16
Optimizer: Adam
Learning rate: 0.001
Loss: BCE + Dice Loss
    """)

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Brain MRI AI Research Platform | "
    "Deep Learning Medical Imaging Project"
)
