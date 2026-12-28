import streamlit as st

# CUSTOM CSS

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

st.set_page_config(
    page_title="MRI Prediction | Brain MRI AI",
    page_icon="🔬",
    layout="wide"
)

st.title("🔬 MRI Prediction")

st.info(
    "MRI Prediction module is under development."
)

st.markdown("""
### Upcoming Features

- Upload T1 MRI
- Upload T1Gd MRI
- Upload T2 MRI
- Upload FLAIR MRI
- Run 2D U-Net inference
- Visualize tumor segmentation
- Export prediction results
""")

if st.button("🏠 Back to Project Overview"):
    st.switch_page("app.py")