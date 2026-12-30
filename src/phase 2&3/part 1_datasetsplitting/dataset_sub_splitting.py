
import random
import json
import shutil
from pathlib import Path

# ==========================================
# 1. CONFIGURATION
# ==========================================

RANDOM_SEED = 42
NUM_PARTS = 5

# File nằm trong code/src/phase 2/part 1_datasetsplitting
ROOT_DIR = Path(__file__).resolve().parents[3]

DATASET_DIR = ROOT_DIR / "dataset"
SPLITTING_DIR = ROOT_DIR / "dataset_splitting"

SPLITS = ["train", "validation", "test"]


# ==========================================
# 2. SPLIT PATIENTS
# ==========================================

def split_patients(patient_ids, num_parts, seed):

    patient_ids = sorted(patient_ids)

    rng = random.Random(seed)
    rng.shuffle(patient_ids)

    parts = [[] for _ in range(num_parts)]

    for i, patient_id in enumerate(patient_ids):
        parts[i % num_parts].append(patient_id)

    return parts


# ==========================================
# 3. READ TXT FILE
# ==========================================

def read_patient_ids(txt_path):

    if not txt_path.exists():
        raise FileNotFoundError(
            f"TXT file not found: {txt_path}"
        )

    with open(txt_path, "r", encoding="utf-8") as f:
        patient_ids = [
            line.strip()
            for line in f
            if line.strip()
        ]

    if len(patient_ids) != len(set(patient_ids)):
        raise ValueError(
            f"Duplicate patient IDs found in {txt_path.name}"
        )

    return patient_ids


# ==========================================
# 4. PROCESS DATASET FOLDERS
# ==========================================

def process_dataset_folder(split_name):

    print(f"\nProcessing dataset/{split_name}...")

    split_dir = DATASET_DIR / split_name

    if not split_dir.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {split_dir}"
        )

    existing_parts = [
        split_dir / f"part_{i}"
        for i in range(1, NUM_PARTS + 1)
    ]

    existing_count = sum(p.exists() for p in existing_parts)

    # --------------------------------------
    # CASE 1: PART FOLDERS ALREADY EXIST
    # --------------------------------------

    if existing_count > 0:

        if existing_count != NUM_PARTS:
            raise RuntimeError(
                f"Incomplete part folders in {split_name}. "
                "Please check the dataset manually."
            )

        parts = []

        for part_dir in existing_parts:

            if not part_dir.is_dir():
                raise NotADirectoryError(part_dir)

            patient_ids = sorted([
                p.name
                for p in part_dir.iterdir()
                if p.is_dir()
            ])

            parts.append(patient_ids)

        # Check whether patient folders remain outside parts
        remaining_patients = [
            p.name
            for p in split_dir.iterdir()
            if p.is_dir() and p not in existing_parts
        ]

        if remaining_patients:
            raise RuntimeError(
                f"Unsorted patient folders remain in {split_name}. "
                "Please check the dataset manually."
            )

        print("Existing part folders detected.")
        print("Keeping the current patient assignments.")

    # --------------------------------------
    # CASE 2: ORIGINAL FOLDERS
    # --------------------------------------

    else:

        patient_dirs = sorted([
            p
            for p in split_dir.iterdir()
            if p.is_dir()
        ])

        patient_ids = [p.name for p in patient_dirs]

        if not patient_ids:
            raise ValueError(
                f"No patient folders found in {split_name}"
            )

        # Split patients
        parts = split_patients(
            patient_ids,
            NUM_PARTS,
            RANDOM_SEED
        )

        # Create part folders and move patients
        for i, part_ids in enumerate(parts, start=1):

            part_dir = split_dir / f"part_{i}"
            part_dir.mkdir(parents=True, exist_ok=True)

            for patient_id in part_ids:

                source = split_dir / patient_id
                destination = part_dir / patient_id

                shutil.move(
                    str(source),
                    str(destination)
                )

            print(
                f"{split_name}/part_{i}: "
                f"{len(part_ids)} patients"
            )

    return parts


# ==========================================
# 5. SPLIT TXT FILES
# ==========================================

def process_txt_files(split_name, folder_parts):

    print(f"\nProcessing {split_name}.txt...")

    source_txt = SPLITTING_DIR / f"{split_name}.txt"

    patient_ids = read_patient_ids(source_txt)

    # All patient IDs from dataset folders
    folder_patient_ids = {
        patient_id
        for part in folder_parts
        for patient_id in part
    }

    # Check whether TXT and dataset contain
    # exactly the same patients

    if set(patient_ids) != folder_patient_ids:

        missing_in_txt = folder_patient_ids - set(patient_ids)
        missing_in_dataset = set(patient_ids) - folder_patient_ids

        raise ValueError(
            f"Patient ID mismatch in {split_name}:\n"
            f"Missing in TXT: {missing_in_txt}\n"
            f"Missing in dataset: {missing_in_dataset}"
        )

    # Create a mapping from patient ID to part
    patient_to_part = {}

    for i, part_ids in enumerate(folder_parts, start=1):

        for patient_id in part_ids:
            patient_to_part[patient_id] = i

    # Group TXT IDs according to dataset folders
    txt_parts = [
        []
        for _ in range(NUM_PARTS)
    ]

    for patient_id in patient_ids:

        part_index = patient_to_part[patient_id] - 1

        txt_parts[part_index].append(patient_id)

    # Create split-specific output folder
    output_dir = SPLITTING_DIR / split_name

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save five TXT files
    for i, part_ids in enumerate(txt_parts, start=1):

        # Sort patient IDs alphabetically
        part_ids = sorted(part_ids)

        output_txt = (
            output_dir /
            f"{split_name}_part_{i}.txt"
        )

        with open(
            output_txt,
            "w",
            encoding="utf-8"
        ) as f:

            if part_ids:
                f.write("\n".join(part_ids) + "\n")

        print(
            f"{output_txt.name}: "
            f"{len(part_ids)} patients"
        )

    return txt_parts


# ==========================================
# 6. MAIN PROCESSING
# ==========================================

def main():

    print("=" * 50)
    print("DATASET SUB-SPLITTING")
    print("=" * 50)

    SPLITTING_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    all_config = {}

    for split_name in SPLITS:

        # Step 1: Split or read existing folders
        folder_parts = process_dataset_folder(
            split_name
        )

        # Step 2: Split corresponding TXT file
        txt_parts = process_txt_files(
            split_name,
            folder_parts
        )

        # Step 3: Verify folder and TXT consistency
        for i in range(NUM_PARTS):

            assert set(folder_parts[i]) == set(txt_parts[i]), (
                f"Verification failed: "
                f"{split_name}/part_{i + 1}"
            )

        # Step 4: Save configuration
        all_config[split_name] = {
            f"part_{i}": part_ids
            for i, part_ids in enumerate(folder_parts, start=1)
        }

    # ======================================
    # 7. SAVE CONFIGURATION
    # ======================================

    output_json = SPLITTING_DIR / "sub_split_config.json"

    with open(
        output_json,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            all_config,
            f,
            indent=4
        )

    # ======================================
    # 8. FINAL SUMMARY
    # ======================================

    print("\n" + "=" * 50)
    print("DATASET SUB-SPLITTING COMPLETED!")
    print("=" * 50)

    for split_name in SPLITS:

        print(f"\n{split_name.upper()}")

        for i in range(1, NUM_PARTS + 1):

            count = len(
                all_config[split_name][f"part_{i}"]
            )

            print(
                f"Part {i}: {count} patients"
            )

    print("\nAll datasets and TXT files verified successfully!")


if __name__ == "__main__":
    main()
