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

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #0B1120;
    color: #E2E8F0;
}

/* General text */
.stApp p,
.stApp li,
.stApp label {
    color: #CBD5E1;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #111827;
}

[data-testid="stSidebar"] * {
    color: #E2E8F0 !important;
}

/* Sidebar caption */
[data-testid="stSidebar"] .stCaption {
    color: #94A3B8 !important;
}

/* HERO */
.hero {
    padding: 32px;
    border-radius: 16px;
    background: linear-gradient(
        120deg,
        #172554,
        #164E63
    );
    margin-bottom: 25px;
}

.hero h1 {
    color: #FFFFFF;
    font-size: 36px;
    font-weight: 700;
}

.hero p {
    color: #E2E8F0;
    font-size: 17px;
    line-height: 1.7;
}

/* Section titles */
.section-title {
    color: #38BDF8 !important;
    font-size: 23px;
    font-weight: 700;
}

/* Metric values */
[data-testid="stMetricValue"] {
    color: #38BDF8 !important;
}

[data-testid="stMetricLabel"] {
    color: #CBD5E1 !important;
}

/* Divider */
hr {
    border-color: #334155;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.title("🧠 Brain MRI AI")

    st.caption("Medical Imaging Research Platform")

    st.divider()

    st.markdown("### Navigation")

    st.markdown("""
    - 🏠 Project Overview
    - 📊 Training Results
    - 🔬 MRI Prediction
    """)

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
