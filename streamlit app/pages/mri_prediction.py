from __future__ import annotations

import gzip
import json
import sys
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
import streamlit as st
import torch
import plotly.graph_objects as go

# Must be the first Streamlit command.
st.set_page_config(
    page_title="MRI Prediction | Brain MRI AI",
    page_icon="🔬",
    layout="wide",
)

# ============================================================
# CONFIGURATION / PATH DISCOVERY
# ============================================================
APP_DIR = Path(__file__).resolve().parent
MODALITIES = ("t1", "t1ce", "t2", "flair")
MODALITY_LABELS = ("T1", "T1Gd", "T2", "FLAIR")
THRESHOLD = 0.5
INFERENCE_BATCH_SIZE = 4


def discover_project_files():
    """Find the existing project model directory without hardcoding a drive path."""
    roots = [APP_DIR, *APP_DIR.parents, Path.cwd(), *Path.cwd().parents]
    seen = set()
    for root in roots:
        root = root.resolve()
        if root in seen:
            continue
        seen.add(root)
        candidates = [root, root / "code", root / "part 3_data loading"]
        for candidate in candidates:
            model_dir = candidate / "unet 2d" / "model"
            checkpoint = model_dir / "check point" / "best_model.pth"
            config = model_dir / "test_split_config.json"
            if checkpoint.is_file() and config.is_file():
                return candidate, model_dir, checkpoint, config
    return None, None, None, None

# code/
PROJECT_ROOT = APP_DIR.parent.parent

# Model directory
MODEL_DIR = (
    PROJECT_ROOT
    / "src"
    / "phase 2"
    / "part 3_data loading"
    / "unet 2d"
    / "model"
)

# Model files
CHECKPOINT_PATH = (
    MODEL_DIR / "check point" / "best_model.pth"
)

CONFIG_PATH = MODEL_DIR / "test_split_config.json"

# Processed dataset
PROCESSED_DIR = PROJECT_ROOT / "processed_dataset"

# Validate paths
assert MODEL_DIR.exists(), f"Model directory not found: {MODEL_DIR}"
assert CHECKPOINT_PATH.exists(), f"Checkpoint not found: {CHECKPOINT_PATH}"
assert CONFIG_PATH.exists(), f"Config not found: {CONFIG_PATH}"
assert PROCESSED_DIR.exists(), f"Dataset not found: {PROCESSED_DIR}"

# ============================================================
# THEME
# ============================================================
st.markdown(
    """
    <style>
    .stApp { background:#0B1120; color:#E2E8F0; }
    [data-testid="stSidebar"] { background:#111827; }
    [data-testid="stSidebar"] * { color:#E2E8F0; }
    header[data-testid="stHeader"], [data-testid="stToolbar"] {
        background:#102A56 !important;
    }
    [data-testid="stDecoration"] { background:#102A56 !important; }
    h1,h2,h3 { color:#F1F5F9; }
    .section-title { color:#38BDF8; font-size:22px; font-weight:700; }
    .stButton > button, .stDownloadButton > button {
        background:#102A56 !important; color:#FFFFFF !important;
        border:1px solid #38BDF8 !important; border-radius:10px !important;
        font-weight:600 !important; transition:all .2s ease-in-out !important;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        background:#0E7490 !important; transform:translateY(-2px);
        box-shadow:0 4px 12px rgba(56,189,248,.22);
    }
    [data-testid="stSidebar"] .stButton > button {
        background:#172033 !important; border-color:#263449 !important;
        text-align:left !important;
    }
    [data-testid="stSidebar"] .stButton > button:hover {
        background:#164E63 !important; border-color:#38BDF8 !important;
    }
    [data-testid="stSidebarNav"] { display:none !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown("""<style>

/* ===== HIGH-CONTRAST SELECTBOX / DROPDOWN / FORM CONTROLS ===== */
.stApp, [data-testid="stAppViewContainer"] {
    color: #F8FAFC !important;
}
.stApp label, [data-testid="stWidgetLabel"] p,
[data-testid="stMarkdownContainer"] p,
[data-testid="stCaptionContainer"] {
    color: #E2EAF5 !important;
}

/* Selectbox closed control */
div[data-baseweb="select"] > div {
    background-color: #172A43 !important;
    border: 1.5px solid #7DD3FC !important;
    border-radius: 9px !important;
}
div[data-baseweb="select"] input,
div[data-baseweb="select"] div,
div[data-baseweb="select"] span {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}
div[data-baseweb="select"] svg {
    fill: #FFFFFF !important;
    color: #FFFFFF !important;
}
div[data-baseweb="select"] > div:hover {
    background-color: #203D60 !important;
    border-color: #BAE6FD !important;
}
div[data-baseweb="select"] > div:focus-within {
    border-color: #FDE68A !important;
    box-shadow: 0 0 0 2px rgba(253,230,138,.25) !important;
}

/* Dropdown menu and options */
div[data-baseweb="popover"],
div[data-baseweb="menu"],
ul[role="listbox"] {
    background-color: #142238 !important;
    border: 1px solid #7DD3FC !important;
}
li[role="option"],
div[role="option"] {
    background-color: #142238 !important;
    color: #F8FAFC !important;
}
li[role="option"] *,
div[role="option"] * {
    color: #F8FAFC !important;
    -webkit-text-fill-color: #F8FAFC !important;
}
li[role="option"]:hover,
div[role="option"]:hover,
li[aria-selected="true"],
div[aria-selected="true"] {
    background-color: #075985 !important;
    color: #FFFFFF !important;
}

/* Radio options and labels */
[data-testid="stRadio"] label,
[data-testid="stRadio"] label p,
[data-testid="stRadio"] div[role="radiogroup"] * {
    color: #F8FAFC !important;
}

/* File uploader and other inputs */
.stTextInput input, .stNumberInput input, .stTextArea textarea,
[data-testid="stFileUploader"] section {
    background-color: #172A43 !important;
    color: #FFFFFF !important;
    border-color: #7DD3FC !important;
}
.stTextInput input::placeholder, .stTextArea textarea::placeholder {
    color: #CBD5E1 !important;
    opacity: 1 !important;
}

</style>""", unsafe_allow_html=True)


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


/* =========================================
   CUSTOM UPLOAD - HIGH CONTRAST
========================================= */

/* Upload area */
.stApp [data-testid="stFileUploader"] section {
    background-color: #1B3555 !important;
    border: 1.5px solid #67E8F9 !important;
    border-radius: 12px !important;
}

/* All text inside upload area */
.stApp [data-testid="stFileUploader"] section,
.stApp [data-testid="stFileUploader"] section p,
.stApp [data-testid="stFileUploader"] section span,
.stApp [data-testid="stFileUploader"] section small,
.stApp [data-testid="stFileUploader"] section div {
    color: #F8FAFC !important;
    -webkit-text-fill-color: #F8FAFC !important;
}

/* Upload icon */
.stApp [data-testid="stFileUploader"] section svg {
    fill: #BAE6FD !important;
    color: #BAE6FD !important;
}

/* Browse files button */
.stApp [data-testid="stFileUploader"] button {
    background-color: #075985 !important;
    color: #FFFFFF !important;
    border: 1.5px solid #67E8F9 !important;
    font-weight: 700 !important;
}

/* Browse files button hover */
.stApp [data-testid="stFileUploader"] button:hover {
    background-color: #67E8F9 !important;
    color: #082F49 !important;
    border-color: #FFFFFF !important;
}

/* Drag and drop hover */
.stApp [data-testid="stFileUploader"] section:hover {
    background-color: #23466D !important;
    border-color: #FFFFFF !important;
}

/* Uploaded file name */
.stApp [data-testid="stFileUploader"] [data-testid="stFileUploaderFileName"] {
    color: #FFFFFF !important;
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



# ============================================================
# MODEL / DATA HELPERS
# ============================================================
@st.cache_resource(show_spinner="Loading trained 2D U-Net...")
def load_model(checkpoint_path: str, model_dir: str, device_name: str):
    model_path = Path(model_dir)
    if str(model_path) not in sys.path:
        sys.path.insert(0, str(model_path))
    from unet2d import UNet2D

    device = torch.device(device_name)
    model = UNet2D(in_channels=4, out_channels=1, base_channels=16).to(device)
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)
    state = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state, strict=True)
    model.eval()
    epoch = checkpoint.get("epoch", "unknown") if isinstance(checkpoint, dict) else "unknown"
    return model, device, epoch


def zscore_like_training(volume: np.ndarray) -> np.ndarray:
    """Exact normalization rule from normalization.py: finite non-zero voxels only."""
    volume = np.asarray(volume, dtype=np.float32)
    valid = np.isfinite(volume) & (volume != 0)
    if not valid.any():
        raise ValueError("MRI volume contains no finite non-zero voxels.")
    mean = float(volume[valid].mean())
    std = float(volume[valid].std())
    if std < 1e-8:
        raise ValueError("MRI volume has near-zero standard deviation.")
    normalized = np.zeros_like(volume, dtype=np.float32)
    normalized[valid] = (volume[valid] - mean) / std
    return normalized


def validate_nifti_images(images):
    reference_shape = images[0].shape
    reference_affine = images[0].affine
    for label, image in zip(MODALITY_LABELS[1:], images[1:]):
        if image.shape != reference_shape:
            raise ValueError(f"{label} shape {image.shape} differs from T1 {reference_shape}.")
        if not np.allclose(image.affine, reference_affine, atol=1e-4):
            raise ValueError(f"{label} affine/orientation differs from T1.")
    if len(reference_shape) != 3:
        raise ValueError(f"Expected 3D MRI volumes, got shape {reference_shape}.")
    return reference_shape


def load_demo_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = json.load(f)
    demo_records = config.get("streamlit_demo", [])
    if not demo_records:
        raise ValueError("No streamlit_demo patient list found in test_split_config.json.")
    return demo_records


def load_demo_patient(record):
    patient_id, part = record["patient_id"], record["part"]
    patient_dir = PROJECT_ROOT / "processed_dataset" / "test" / part / patient_id
    paths = [patient_dir / f"{patient_id}_{mod}.nii.gz" for mod in MODALITIES]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing preprocessed modality file(s):\n" + "\n".join(missing))
    images = [nib.load(str(p)) for p in paths]
    validate_nifti_images(images)
    volumes = [img.get_fdata(dtype=np.float32) for img in images]
    if not all(np.isfinite(v).all() for v in volumes):
        raise ValueError(f"NaN/Inf detected in processed MRI for {patient_id}.")
    # Demo data is already normalized by the project's normalization.py.
    return np.stack(volumes, axis=0).astype(np.float32), images[0], patient_id


def load_uploaded_patient(uploaded_files):
    """Load four uploaded NIfTI files safely and normalize them."""
    with tempfile.TemporaryDirectory() as temp_dir:
        images = []
        for modality in MODALITIES:
            uploaded = uploaded_files[modality]
            if uploaded is None:
                raise ValueError(f"Please upload the {modality.upper()} volume.")

            suffix = ".nii.gz" if uploaded.name.lower().endswith(".nii.gz") else ".nii"
            temp_path = Path(temp_dir) / f"{modality}{suffix}"
            temp_path.write_bytes(uploaded.getvalue())
            images.append(nib.load(str(temp_path)))

        validate_nifti_images(images)

        normalized = []
        for image in images:
            volume = image.get_fdata(dtype=np.float32)
            normalized.append(zscore_like_training(volume))

        # Keep a memory-backed reference image after the temporary files are removed.
        reference = nib.Nifti1Image(
            np.zeros(images[0].shape, dtype=np.uint8),
            images[0].affine,
            images[0].header.copy(),
        )
        return np.stack(normalized, axis=0).astype(np.float32), reference, "Custom upload"


@torch.inference_mode()
def run_inference(model, device, image_4d, batch_size=INFERENCE_BATCH_SIZE):
    """Input [4,H,W,D], predict slices on axis 2, return [H,W,D] binary mask."""
    if image_4d.ndim != 4 or image_4d.shape[0] != 4:
        raise ValueError(f"Expected [4,H,W,D], received {image_4d.shape}.")
    _, height, width, depth = image_4d.shape
    prediction = np.zeros((height, width, depth), dtype=np.uint8)
    for start in range(0, depth, batch_size):
        stop = min(start + batch_size, depth)
        batch = np.stack([image_4d[:, :, :, z] for z in range(start, stop)], axis=0)
        tensor = torch.from_numpy(batch).to(device=device, dtype=torch.float32)
        logits = model(tensor)
        mask = (torch.sigmoid(logits) >= THRESHOLD)[:, 0].cpu().numpy().astype(np.uint8)
        for offset, z in enumerate(range(start, stop)):
            prediction[:, :, z] = mask[offset]
    return prediction


def make_overlay_figure(volume, prediction, slice_index, modality_index=0):
    mri_slice = volume[modality_index, :, :, slice_index]
    mask_slice = prediction[:, :, slice_index]
    fig = go.Figure()
    fig.add_trace(go.Heatmap(z=mri_slice.T, colorscale="Gray", showscale=False, name="MRI"))
    overlay = np.where(mask_slice.T > 0, 1.0, np.nan)
    fig.add_trace(go.Heatmap(
        z=overlay, colorscale=[[0, "rgba(0,220,255,0.0)"], [1, "rgba(0,220,255,0.65)"]],
        showscale=False, name="Predicted tumor", hoverinfo="skip", opacity=0.75
    ))
    fig.update_layout(
        title=f"{MODALITY_LABELS[modality_index]} · Axial slice {slice_index + 1}/{volume.shape[3]}",
        height=520, margin=dict(l=5, r=5, t=45, b=5),
        paper_bgcolor="#0B1120", plot_bgcolor="#0B1120", font_color="#E2E8F0",
        xaxis=dict(visible=False, scaleanchor="y"), yaxis=dict(visible=False),
    )
    return fig



def make_processed_figure(volume, slice_index, modality_index=0):
    """Display the selected preprocessed MRI slice without segmentation overlay."""
    mri_slice = volume[modality_index, :, :, slice_index]
    fig = go.Figure()
    fig.add_trace(go.Heatmap(
        z=mri_slice.T,
        colorscale="Gray",
        showscale=False,
        name="Processed MRI",
    ))
    fig.update_layout(
        title=f"{MODALITY_LABELS[modality_index]} · Axial slice {slice_index + 1}/{volume.shape[3]}",
        height=520,
        margin=dict(l=5, r=5, t=45, b=5),
        paper_bgcolor="#0B1120",
        plot_bgcolor="#0B1120",
        font_color="#E2E8F0",
        xaxis=dict(visible=False, scaleanchor="y"),
        yaxis=dict(visible=False),
    )
    return fig


def nifti_bytes(mask, reference_image):
    header = reference_image.header.copy()
    header.set_data_dtype(np.uint8)
    output = nib.Nifti1Image(mask.astype(np.uint8), reference_image.affine, header)
    # NIfTI-1 byte serialization followed by gzip for a .nii.gz download.
    return gzip.compress(output.to_bytes())

# ============================================================
# SIDEBAR NAVIGATION
# ============================================================
with st.sidebar:
    st.title("🧠 Brain MRI AI")
    st.caption("Medical Imaging Research Platform")
    st.divider()
    st.markdown("### Navigation")
    if st.button("🏠  Project Overview", use_container_width=True, key="nav_overview"):
        st.switch_page("app.py")
    if st.button("📊  Training Results", use_container_width=True, key="nav_training"):
        st.switch_page("pages/training_result.py")
    st.markdown("🔬  MRI Prediction")
    st.divider()
    st.caption("Research Project | BraTS 2021")
    st.caption("Model: 2D U-Net")

# ============================================================
# PAGE HEADER
# ============================================================
st.title("🔬 MRI Prediction")
st.caption("AI-powered brain tumor segmentation · BraTS 2021 · 2D U-Net")

if PROJECT_ROOT is None:
    st.error("Cannot locate the project model directory. Expected 'unet 2d/model/check point/best_model.pth' and 'test_split_config.json'.")
    st.info("Keep the Streamlit app within the project folder tree, or edit the path discovery section at the top of this file.")
    st.stop()

# Model metadata and load status
with st.expander("Model information", expanded=False):
    st.write({
        "Architecture": "2D U-Net",
        "Input modalities": "T1 → T1Gd → T2 → FLAIR",
        "Input channels": 4,
        "Output channels": 1,
        "Threshold": THRESHOLD,
        "Checkpoint": str(CHECKPOINT_PATH),
        "Device": "CUDA" if torch.cuda.is_available() else "CPU",
    })

mode = st.radio("Input mode", ["Demo Mode", "Custom Upload"], horizontal=True)

if st.session_state.get("mri_input_mode") != mode:
    st.session_state["mri_input_mode"] = mode
    st.session_state.pop("mri_loaded_data", None)
    st.session_state.pop("mri_prediction_result", None)
    st.session_state.pop("loaded_demo_label", None)

if mode == "Demo Mode":
    try:
        demo_records = load_demo_config()
        labels = [f"{r['patient_id']}  ·  {r['part']}" for r in demo_records]
        selected_label = st.selectbox("Select a Demo patient", labels, key="demo_patient_select")
        selected_record = demo_records[labels.index(selected_label)]

        if st.session_state.get("loaded_demo_label") != selected_label:
            with st.spinner("Loading processed MRI volumes..."):
                volume, reference_image, patient_name = load_demo_patient(selected_record)
                st.session_state["mri_loaded_data"] = {
                    "volume": volume, "reference": reference_image, "patient": patient_name,
                }
                st.session_state["loaded_demo_label"] = selected_label
                st.session_state.pop("mri_prediction_result", None)

        st.caption("Demo volumes are already normalized; no additional normalization is applied.")
    except Exception as exc:
        st.error(f"Cannot load Demo patient: {exc}")

else:
    st.markdown(
        "Upload four registered 3D NIfTI volumes from the same patient. "
        "All four volumes must have matching dimensions and affine."
    )
    upload_cols = st.columns(2)
    uploaded = {}
    for index, (modality, label) in enumerate(zip(MODALITIES, MODALITY_LABELS)):
        with upload_cols[index % 2]:
            uploaded[modality] = st.file_uploader(
                f"{label} MRI (.nii / .nii.gz)",
                type=["nii", "gz"],
                key=f"upload_{modality}",
            )

    if st.button("📂 Load Processed MRI", use_container_width=True, key="load_uploaded_mri"):
        try:
            if any(uploaded[m] is None for m in MODALITIES):
                st.error("Please upload all four modalities first.")
            else:
                with st.spinner("Validating and preprocessing uploaded MRI..."):
                    volume, reference_image, patient_name = load_uploaded_patient(uploaded)
                    st.session_state["mri_loaded_data"] = {
                        "volume": volume, "reference": reference_image, "patient": patient_name,
                    }
                    st.session_state.pop("mri_prediction_result", None)
                    st.success("Processed MRI is ready.")
        except Exception as exc:
            st.error(f"Cannot load uploaded MRI: {exc}")

loaded = st.session_state.get("mri_loaded_data")

if loaded is not None:
    volume = loaded["volume"]
    depth = volume.shape[3]

    st.divider()
    st.markdown('<p class="section-title">MRI Input and AI Segmentation</p>', unsafe_allow_html=True)
    st.caption(f"Patient: {loaded['patient']}")

    # One modality selector and one slice selector control both panels.
    control_col1, control_col2 = st.columns([1, 2])
    with control_col1:
        modality_label = st.selectbox(
            "Shared MRI Modality", MODALITY_LABELS, index=0, key="shared_mri_modality",
        )
    modality_index = MODALITY_LABELS.index(modality_label)
    with control_col2:
        slice_index = st.slider(
            "Shared Axial Slice", min_value=0, max_value=depth - 1,
            value=depth // 2, key=f"shared_axial_slice_{loaded['patient']}",
        )

    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("### ① Processed MRI")
        st.plotly_chart(
            make_processed_figure(volume, slice_index, modality_index),
            use_container_width=True, key="processed_mri_viewer",
        )
        st.caption("Input image after preprocessing / normalization.")

    with right:
        st.markdown("### ② AI Prediction")
        result = st.session_state.get("mri_prediction_result")
        if result is not None and result.get("patient") == loaded["patient"]:
            st.plotly_chart(
                make_overlay_figure(volume, result["prediction"], slice_index, modality_index),
                use_container_width=True, key="prediction_mri_viewer",
            )
            st.caption("Cyan overlay = model-predicted binary tumor region.")
        else:
            st.info("The model prediction will appear here after you click Run MRI Segmentation.")

    if st.button(
        "🚀 Run MRI Segmentation", type="primary",
        use_container_width=True, key="run_mri_segmentation",
    ):
        try:
            with st.spinner("Running 2D U-Net inference across the MRI volume..."):
                model, device, checkpoint_epoch = load_model(
                    str(CHECKPOINT_PATH), str(MODEL_DIR),
                    "cuda" if torch.cuda.is_available() else "cpu",
                )
                prediction = run_inference(model, device, volume)
                st.session_state["mri_prediction_result"] = {
                    "volume": volume, "prediction": prediction,
                    "reference": loaded["reference"], "patient": loaded["patient"],
                    "epoch": checkpoint_epoch,
                }
            st.rerun()
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

    result = st.session_state.get("mri_prediction_result")
    if result is not None and result.get("patient") == loaded["patient"]:
        st.divider()
        st.markdown('<p class="section-title">Prediction Metrics</p>', unsafe_allow_html=True)
        m1, m2, m3, m4 = st.columns(4)
        tumor_voxels = int(result["prediction"].sum())
        voxel_volume_mm3 = abs(float(np.linalg.det(result["reference"].affine[:3, :3])))
        tumor_volume_ml = tumor_voxels * voxel_volume_mm3 / 1000.0
        m1.metric("Predicted tumor voxels", f"{tumor_voxels:,}")
        m2.metric("Predicted volume", f"{tumor_volume_ml:.2f} mL")
        m3.metric("Volume dimensions", " × ".join(map(str, result["prediction"].shape)))
        m4.metric("Checkpoint epoch", str(result["epoch"]))

        download = nifti_bytes(result["prediction"], result["reference"])
        st.download_button(
            "⬇️ Download predicted segmentation (.nii.gz)",
            data=download, file_name=f"{result['patient']}_prediction.nii.gz",
            mime="application/gzip", use_container_width=True,
        )
else:
    st.info("Select a Demo patient or upload four MRI modalities to display the processed MRI.")

st.divider()
st.caption("Brain MRI AI Research Platform · BraTS 2021 · 2D U-Net · For research and demonstration only")
