# ============================================================
# test.py
# Patient-level 3D evaluation for a 2D U-Net trained on BraTS 2021
#
# Uses the SAME:
#   - processed MRI volumes
#   - patient-level train/validation/test split files
#   - 4-modality order: t1, t1ce, t2, flair
#   - slice axis: 2
#   - UNet2D architecture
#
# Default output:
#   model/test_results/patient_metrics.csv
#   model/test_results/test_summary.csv
#
# Optional:
#   --save-predictions  saves one 3D NIfTI prediction per patient.
# ============================================================

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import nibabel as nib
from scipy.ndimage import binary_erosion, distance_transform_edt

from torch.utils.data import ConcatDataset

# ------------------------------------------------------------
# 1. PROJECT PATHS (match train.py)
# ------------------------------------------------------------

MODEL_DIR = Path(__file__).resolve().parent
DATA_LOADING_DIR = MODEL_DIR.parents[1]
PROJECT_ROOT = MODEL_DIR.parents[4]

sys.path.insert(0, str(DATA_LOADING_DIR))
sys.path.insert(0, str(MODEL_DIR))

from data_loading import BraTSDataset, load_patient_ids
from unet2d import UNet2D


PROCESSED_DIR = PROJECT_ROOT / "processed_dataset"
RAW_DIR = PROJECT_ROOT / "dataset"
SPLITS_DIR = PROJECT_ROOT / "dataset_splitting"

CHECKPOINT_DIR = MODEL_DIR / "check point"
BEST_CHECKPOINT = CHECKPOINT_DIR / "best_model.pth"

RESULT_DIR = MODEL_DIR / "test_results"
METRICS_CSV = RESULT_DIR / "patient_metrics.csv"
SUMMARY_CSV = RESULT_DIR / "test_summary.csv"
SUMMARY_JSON = RESULT_DIR / "test_summary.json"
TEST_SPLIT_CONFIG = MODEL_DIR / "test_split_config.json"
PREDICTION_DIR = RESULT_DIR / "predictions"


# ------------------------------------------------------------
# 2. METRICS
# ------------------------------------------------------------

def dice_3d(prediction: np.ndarray, target: np.ndarray,
            smooth: float = 1e-6) -> float:
    """Binary Dice over the complete 3D patient volume."""
    prediction = np.asarray(prediction, dtype=bool)
    target = np.asarray(target, dtype=bool)

    pred_count = int(prediction.sum())
    target_count = int(target.sum())

    if pred_count == 0 and target_count == 0:
        return 1.0

    intersection = int(np.logical_and(prediction, target).sum())
    return float((2.0 * intersection + smooth) /
                 (pred_count + target_count + smooth))


def hd95_3d(prediction: np.ndarray, target: np.ndarray,
            voxel_spacing) -> float:
    """
    Symmetric 95th-percentile Hausdorff distance in millimetres.

    Returns:
        0.0  if both masks are empty.
        NaN  if exactly one mask is empty (distance is undefined).
    """
    prediction = np.asarray(prediction, dtype=bool)
    target = np.asarray(target, dtype=bool)

    pred_count = int(prediction.sum())
    target_count = int(target.sum())

    if pred_count == 0 and target_count == 0:
        return 0.0

    if pred_count == 0 or target_count == 0:
        return float("nan")

    structure = np.ones((3, 3, 3), dtype=bool)

    pred_surface = np.logical_xor(
        prediction, binary_erosion(prediction, structure=structure)
    )
    target_surface = np.logical_xor(
        target, binary_erosion(target, structure=structure)
    )

    # Distance from every voxel to the nearest voxel on the other surface.
    distance_to_target = distance_transform_edt(
        ~target_surface, sampling=voxel_spacing
    )
    distance_to_prediction = distance_transform_edt(
        ~pred_surface, sampling=voxel_spacing
    )

    distances = np.concatenate((
        distance_to_target[pred_surface],
        distance_to_prediction[target_surface]
    ))

    if distances.size == 0:
        return float("nan")

    return float(np.percentile(distances, 95))


# ------------------------------------------------------------
# 3. CHECKPOINT LOADING
# ------------------------------------------------------------

def load_model(checkpoint_path: Path, device: torch.device):
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}\n"
            "Check the 'check point/best_model.pth' path."
        )

    # Checkpoints produced by this project's train.py contain
    # optimizer/RNG state as well as model_state_dict.
    try:
        checkpoint = torch.load(
            checkpoint_path, map_location=device, weights_only=False
        )
    except TypeError:
        # Compatibility with older PyTorch versions.
        checkpoint = torch.load(checkpoint_path, map_location=device)

    if "model_state_dict" not in checkpoint:
        raise KeyError(
            "The checkpoint does not contain 'model_state_dict'. "
            "This test script expects the checkpoint format saved by train.py."
        )

    model = UNet2D(
        in_channels=4,
        out_channels=1,
        base_channels=16
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    checkpoint_epoch = checkpoint.get("epoch", "unknown")
    checkpoint_val_loss = checkpoint.get("validation_loss", "unknown")
    checkpoint_val_dice = checkpoint.get("validation_dice", "unknown")

    print("\n===== CHECKPOINT LOADED =====")
    print("Path:", checkpoint_path)
    print("Checkpoint epoch:", checkpoint_epoch)
    print("Validation loss:", checkpoint_val_loss)
    print("Validation Dice:", checkpoint_val_dice)
    print("Strict state_dict loading: PASSED")

    return model, checkpoint


# ------------------------------------------------------------
# 4. TEST DATASET
# ------------------------------------------------------------

def create_or_load_test_split_config():
    """Create a deterministic 80/20 patient-level partition once, then reuse it."""
    if not SPLITS_DIR.exists():
        raise FileNotFoundError(f"Split directory not found: {SPLITS_DIR}")

    expected_parts = [f"part_{i}" for i in range(1, 6)]
    all_test_records = []

    for part in expected_parts:
        split_file = SPLITS_DIR / "test" / f"test_{part}.txt"
        if not split_file.is_file():
            raise FileNotFoundError(f"Missing test split file: {split_file}")
        patient_ids = load_patient_ids(split_file)
        all_test_records.extend(
            {"part": part, "patient_id": patient_id}
            for patient_id in patient_ids
        )

    all_keys = [(r["part"], r["patient_id"]) for r in all_test_records]
    if len(all_keys) != len(set(all_keys)):
        raise ValueError("Duplicate patient records found across original test parts.")

    if not all_test_records:
        raise RuntimeError("Original Holdout Test Set is empty.")

    # If a populated config exists, validate and reuse it exactly.
    if TEST_SPLIT_CONFIG.is_file():
        with TEST_SPLIT_CONFIG.open("r", encoding="utf-8") as f:
            config = json.load(f)
        quantitative = config.get("quantitative_test", [])
        demo = config.get("streamlit_demo", [])
        if quantitative and demo:
            q_keys = [(r["part"], r["patient_id"]) for r in quantitative]
            d_keys = [(r["part"], r["patient_id"]) for r in demo]
            if len(q_keys) != len(set(q_keys)) or len(d_keys) != len(set(d_keys)):
                raise ValueError("Duplicate patient IDs inside test_split_config.json.")
            if set(q_keys) & set(d_keys):
                raise ValueError("Patient leakage: quantitative and demo groups overlap.")
            if set(q_keys) | set(d_keys) != set(all_keys):
                raise ValueError(
                    "test_split_config.json does not exactly match the current original "
                    "Holdout Test Set. Do not silently regenerate it. Back up the config "
                    "and explicitly recreate the partition if the original test split changed."
                )
            print("Loaded existing patient-level split config:", TEST_SPLIT_CONFIG)
            return config

    # First run: deterministic patient-level 80/20 partition.
    records = sorted(all_test_records, key=lambda r: (r["part"], r["patient_id"]))
    random.Random(42).shuffle(records)
    quantitative_count = int(round(len(records) * 0.80))
    quantitative_count = min(max(1, quantitative_count), len(records) - 1)

    quantitative = records[:quantitative_count]
    demo = records[quantitative_count:]

    config = {
        "schema_version": 1,
        "description": "Patient-level partition of the original Holdout Test Set. "
                       "Quantitative group is reserved for formal metrics; demo group "
                       "is reserved for Streamlit demonstration.",
        "random_seed": 42,
        "quantitative_ratio": 0.80,
        "streamlit_demo_ratio": 0.20,
        "original_test_patient_count": len(records),
        "quantitative_test_patient_count": len(quantitative),
        "streamlit_demo_patient_count": len(demo),
        "quantitative_test": quantitative,
        "streamlit_demo": demo,
    }
    TEST_SPLIT_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    with TEST_SPLIT_CONFIG.open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=4)
    print("Created deterministic patient-level split config:", TEST_SPLIT_CONFIG)
    return config


def build_test_patient_dataset():
    """Build only the 80% quantitative subset; demo IDs are excluded."""
    required_paths = [PROCESSED_DIR, RAW_DIR, SPLITS_DIR]
    missing = [str(path) for path in required_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Required project data path(s) not found:\n- "
            + "\n- ".join(missing)
            + "\n\nCheck the project root and dataset directories."
        )

    config = create_or_load_test_split_config()
    selected = config["quantitative_test"]

    grouped = {}
    for record in selected:
        grouped.setdefault(record["part"], []).append(record["patient_id"])

    patient_datasets = []
    for part in [f"part_{i}" for i in range(1, 6)]:
        patient_ids = grouped.get(part, [])
        if not patient_ids:
            continue
        patient_datasets.append(
            BraTSDataset(
                type="test",
                part=part,
                patient_ids=patient_ids,
                processed_dir=PROCESSED_DIR,
                raw_dir=RAW_DIR,
            )
        )

    if not patient_datasets:
        raise RuntimeError("Quantitative Test subset contains zero patients.")

    test_dataset = ConcatDataset(patient_datasets)
    demo_count = len(config["streamlit_demo"])

    print("\n===== TEST PARTITION SUMMARY =====")
    print("Original Holdout Test patients:", config["original_test_patient_count"])
    print("Quantitative Testing patients:", len(test_dataset))
    print("Streamlit Demo patients (excluded from test.py):", demo_count)
    print("Patient-level separation: PASSED")
    return test_dataset


# ------------------------------------------------------------
# 5. INFERENCE FOR ONE PATIENT
# ------------------------------------------------------------

@torch.inference_mode()
def predict_patient_volume(
    model,
    image: torch.Tensor,
    device: torch.device,
    batch_size: int = 4,
    threshold: float = 0.5
) -> np.ndarray:
    """
    image shape: [4, H, W, D]
    output shape: [H, W, D]

    The 2D model predicts slices along axis 2, matching
    BraTSSliceDataset(slice_axis=2) used during training.
    """
    if image.ndim != 4 or image.shape[0] != 4:
        raise ValueError(
            f"Expected MRI tensor [4,H,W,D], got {tuple(image.shape)}"
        )

    _, height, width, depth = image.shape
    prediction_volume = np.zeros(
        (height, width, depth), dtype=np.uint8
    )

    for start in range(0, depth, batch_size):
        end = min(start + batch_size, depth)

        # [B, 4, H, W], same modality and slice ordering as training.
        slice_batch = torch.stack(
            [image[:, :, :, z] for z in range(start, end)],
            dim=0
        ).to(device=device, dtype=torch.float32, non_blocking=True)

        logits = model(slice_batch)

        if logits.ndim != 4 or logits.shape[1] != 1:
            raise ValueError(
                f"Expected model output [B,1,H,W], got {tuple(logits.shape)}"
            )

        probabilities = torch.sigmoid(logits)
        binary_predictions = probabilities >= threshold

        batch_predictions = (
            binary_predictions[:, 0].to("cpu").numpy().astype(np.uint8)
        )

        for offset, z in enumerate(range(start, end)):
            prediction_volume[:, :, z] = batch_predictions[offset]

    return prediction_volume


# ------------------------------------------------------------
# 6. SAVE OPTIONAL NIFTI PREDICTION
# ------------------------------------------------------------

def save_prediction_nifti(
    prediction: np.ndarray,
    reference_mask_path: Path,
    output_path: Path
):
    reference = nib.load(str(reference_mask_path))
    header = reference.header.copy()
    header.set_data_dtype(np.uint8)

    output_image = nib.Nifti1Image(
        prediction.astype(np.uint8),
        affine=reference.affine,
        header=header
    )
    nib.save(output_image, str(output_path))


# ------------------------------------------------------------
# 7. RUN COMPLETE PATIENT-LEVEL TEST
# ------------------------------------------------------------

def evaluate(
    model,
    test_dataset,
    device,
    batch_size=4,
    threshold=0.5,
    save_predictions=False
):
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    if save_predictions:
        PREDICTION_DIR.mkdir(parents=True, exist_ok=True)

    patient_rows = []
    total_start = time.time()

    print("\n===== START HOLDOUT TESTING =====")
    print("Device:", device)
    print("Inference batch size:", batch_size)
    print("Probability threshold:", threshold)
    print("Save NIfTI predictions:", save_predictions)

    # ConcatDataset preserves the five part datasets and their patient IDs.
    global_patient_index = 0

    for part_dataset in test_dataset.datasets:
        part_name = getattr(part_dataset, "part", "unknown")

        for local_index in range(len(part_dataset)):
            sample = part_dataset[local_index]

            patient_id = str(sample["patient_id"])
            image = sample["image"].to(dtype=torch.float32)
            mask = sample["mask"].cpu().numpy()
            target_volume = (mask > 0).astype(np.uint8)

            if not torch.isfinite(image).all():
                raise ValueError(
                    f"NaN/Inf found in MRI input for patient {patient_id}"
                )

            if image.shape[0] != 4:
                raise ValueError(
                    f"Patient {patient_id}: expected 4 modalities, "
                    f"got {image.shape[0]}"
                )

            if tuple(image.shape[1:]) != tuple(target_volume.shape):
                raise ValueError(
                    f"Patient {patient_id}: MRI/mask shape mismatch: "
                    f"{tuple(image.shape[1:])} vs {target_volume.shape}"
                )

            prediction_volume = predict_patient_volume(
                model=model,
                image=image,
                device=device,
                batch_size=batch_size,
                threshold=threshold
            )

            if prediction_volume.shape != target_volume.shape:
                raise ValueError(
                    f"Patient {patient_id}: prediction/target shape mismatch."
                )

            dice_value = dice_3d(prediction_volume, target_volume)

            # Obtain physical voxel spacing from the original segmentation.
            reference_mask_path = (
                RAW_DIR / "test" / part_name / patient_id
                / f"{patient_id}_seg.nii.gz"
            )
            if not reference_mask_path.is_file():
                raise FileNotFoundError(
                    f"Ground-truth NIfTI not found: {reference_mask_path}"
                )

            reference_nii = nib.load(str(reference_mask_path))
            spacing = tuple(float(v) for v in reference_nii.header.get_zooms()[:3])

            hd95_value = hd95_3d(
                prediction_volume, target_volume, spacing
            )

            row = {
                "patient_id": patient_id,
                "part": part_name,
                "dice_3d": dice_value,
                "hd95_mm": hd95_value,
                "prediction_voxels": int(prediction_volume.sum()),
                "ground_truth_voxels": int(target_volume.sum()),
                "volume_shape": "x".join(map(str, target_volume.shape)),
                "voxel_spacing_mm": "x".join(f"{v:.4f}" for v in spacing),
            }
            patient_rows.append(row)

            if save_predictions:
                output_path = PREDICTION_DIR / f"{patient_id}_pred.nii.gz"
                save_prediction_nifti(
                    prediction_volume,
                    reference_mask_path,
                    output_path
                )

            global_patient_index += 1

            hd95_display = (
                f"{hd95_value:.3f} mm"
                if np.isfinite(hd95_value) else "undefined"
            )
            print(
                f"[{global_patient_index}/{len(test_dataset)}] "
                f"{patient_id} | Dice: {dice_value:.4f} | "
                f"HD95: {hd95_display}"
            )

            # Release references before loading the next patient.
            del image, mask, target_volume, prediction_volume

    if not patient_rows:
        raise RuntimeError("No patient was evaluated.")

    # Save patient-level metrics.
    with METRICS_CSV.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=list(patient_rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(patient_rows)

    dice_values = np.asarray(
        [row["dice_3d"] for row in patient_rows], dtype=np.float64
    )
    hd95_values = np.asarray(
        [row["hd95_mm"] for row in patient_rows], dtype=np.float64
    )
    valid_hd95 = hd95_values[np.isfinite(hd95_values)]

    summary = {
        "evaluated_patients": len(patient_rows),
        "mean_dice_3d": float(np.mean(dice_values)),
        "std_dice_3d": float(np.std(dice_values, ddof=1))
            if len(dice_values) > 1 else 0.0,
        "median_dice_3d": float(np.median(dice_values)),
        "min_dice_3d": float(np.min(dice_values)),
        "max_dice_3d": float(np.max(dice_values)),
        "mean_hd95_mm": float(np.mean(valid_hd95))
            if len(valid_hd95) else None,
        "median_hd95_mm": float(np.median(valid_hd95))
            if len(valid_hd95) else None,
        "hd95_valid_patients": int(len(valid_hd95)),
        "hd95_undefined_patients": int(len(hd95_values) - len(valid_hd95)),
        "threshold": float(threshold),
        "slice_axis": 2,
        "evaluation_level": "3D patient-level",
        "elapsed_seconds": float(time.time() - total_start),
    }

    with SUMMARY_JSON.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    with SUMMARY_CSV.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)

    print("\n===== HOLDOUT TEST SUMMARY =====")
    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nSaved files:")
    print("Patient metrics:", METRICS_CSV)
    print("Test summary:", SUMMARY_CSV)
    print("Test summary JSON:", SUMMARY_JSON)
    if save_predictions:
        print("NIfTI predictions:", PREDICTION_DIR)

    return summary


# ------------------------------------------------------------
# 8. COMMAND LINE
# ------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate BraTS 2021 2D U-Net on the patient-level holdout test set."
    )
    parser.add_argument(
        "--batch-size", type=int, default=4,
        help="Number of 2D slices per inference batch (default: 4)."
    )
    parser.add_argument(
        "--threshold", type=float, default=0.5,
        help="Sigmoid probability threshold (default: 0.5)."
    )
    parser.add_argument(
        "--save-predictions", action="store_true",
        help="Save each reconstructed 3D prediction as NIfTI."
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1.")
    if not 0.0 < args.threshold < 1.0:
        raise ValueError("--threshold must be between 0 and 1.")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("========================================")
    print("  BraTS 2021 QUANTITATIVE TESTING (80%)")
    print("========================================")
    print("Project root:", PROJECT_ROOT)
    print("Model directory:", MODEL_DIR)
    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    model, checkpoint = load_model(BEST_CHECKPOINT, device)
    test_dataset = build_test_patient_dataset()

    evaluate(
        model=model,
        test_dataset=test_dataset,
        device=device,
        batch_size=args.batch_size,
        threshold=args.threshold,
        save_predictions=args.save_predictions
    )


if __name__ == "__main__":
    main()
