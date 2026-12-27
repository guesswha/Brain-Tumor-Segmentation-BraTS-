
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
    .stApp {
        background-color: #0B1120;
        color: #E2E8F0;
    }

    [data-testid="stSidebar"] {
        background-color: #111827;
    }

    .hero {
        padding: 30px;
        border-radius: 16px;
        background: linear-gradient(
            120deg,
            #172554,
            #164E63
        );
        margin-bottom: 25px;
    }

    .hero h1 {
        color: white;
        font-size: 36px;
    }

    .hero p {
        color: #CBD5E1;
        font-size: 17px;
    }

    .metric-card {
        background-color: #172033;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #263449;
    }

    .section-title {
        color: #38BDF8;
        font-size: 23px;
        font-weight: 700;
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

st.markdown("""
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
""", unsafe_allow_html=True)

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

        with col:

            st.markdown(
                f"""
                <div class="metric-card"
                     style="margin-bottom:15px;">

                    <h2 style="color:#38BDF8">
                        {number}
                    </h2>

                    <h4>{title}</h4>

                    <p style="color:#94A3B8">
                        {description}
                    </p>

                </div>
                """,
                unsafe_allow_html=True
            )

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
