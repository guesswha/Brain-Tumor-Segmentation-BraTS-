from pathlib import Path

import nibabel as nib
import numpy as np

part_run = int(input("Which part of the dataset do you want the code to run on?\nEnter 1 for part_1, 2 for part_2, 3 for part_3, 4 for part_4, 5 for part_5\n"))
part = f"part_{part_run}"

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATASET_DIR = PROJECT_ROOT / "dataset"

OUTPUT_DIR = PROJECT_ROOT / "processed_dataset"

SPLITS = [
    "train",
    "validation",
    "test"
]

PARTS = [
    "part_1",
    "part_2",
    "part_3",
    "part_4",
    "part_5"
]

MODALITIES = {
    "t1": "_t1.nii.gz",
    "t1ce": "_t1ce.nii.gz",
    "t2": "_t2.nii.gz",
    "flair": "_flair.nii.gz"
}

def normalize_mri(volume):

    # Convert to float32
    volume = volume.astype(np.float32)

    # Create non-zero mask
    mask = np.isfinite(volume) & (volume != 0)

    # Check valid voxels
    if not np.any(mask):
        raise ValueError("No valid voxels found")

    # Calculate mean and standard deviation
    mean = volume[mask].mean()
    std = volume[mask].std()

    # Check standard deviation
    if std < 1e-8:
        raise ValueError("Invalid standard deviation")

    # Create output volume
    normalized = np.zeros_like(
        volume,
        dtype=np.float32
    )

    # Apply Z-score
    normalized[mask] = (
        volume[mask] - mean
    ) / std

    return normalized

def process_patient(patient_dir, output_dir):

    patient_id = patient_dir.name

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    for modality, suffix in MODALITIES.items():

        input_path = patient_dir / (
            patient_id + suffix
        )

        if not input_path.exists():
            raise FileNotFoundError(
                f"Missing MRI file: {input_path}"
            )

        img = nib.load(str(input_path))

        volume = img.get_fdata(
            dtype=np.float32
        )

        normalized = normalize_mri(volume)

        output_path = output_dir / (
            patient_id + suffix
        )

        header = img.header.copy()
        header.set_data_dtype(np.float32)

        normalized_img = nib.Nifti1Image(
            normalized,
            img.affine,
            header
        )

        nib.save(
            normalized_img,
            str(output_path)
        )

        print(
            f"Processed {patient_id} - {modality}"
        )

def process_dataset():

    total_patients = 0

    print(f"\nSelected dataset part: {part}")

    for split in SPLITS:

        # Input directory
        part_dir = (
            DATASET_DIR / split / part
        )

        # Output directory
        output_part_dir = (
            OUTPUT_DIR / split / part
        )

        if not part_dir.exists():
            raise FileNotFoundError(
                f"Missing directory: {part_dir}"
            )

        # Get patient directories
        patient_dirs = sorted(
            path for path in part_dir.iterdir()
            if path.is_dir()
        )

        print(f"\nProcessing {split}/{part}")
        print(f"Patients found: {len(patient_dirs)}")

        # Process each patient
        for patient_dir in patient_dirs:

            output_patient_dir = (
                output_part_dir / patient_dir.name
            )

            process_patient(
                patient_dir,
                output_patient_dir
            )

            total_patients += 1

    print("\nNormalization completed!")
    print(f"Selected part: {part}")
    print(f"Total patients processed: {total_patients}")

if __name__ == "__main__":

    process_dataset()