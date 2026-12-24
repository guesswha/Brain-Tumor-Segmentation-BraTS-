
import json
from pathlib import Path

# ==========================================
# 1. CONFIGURATION
# ==========================================

RANDOM_SEED = 42
NUM_PARTS = 5

ROOT_DIR = Path(__file__).resolve().parents[3]

DATASET_DIR = ROOT_DIR / "dataset"
SPLITTING_DIR = ROOT_DIR / "dataset_splitting"

SPLITS = ["train", "validation", "test"]


# ==========================================
# 2. READ PATIENT IDS
# ==========================================

def get_patient_ids(part_dir):
    """
    Read patient IDs from existing patient folders.
    """

    if not part_dir.exists():
        raise FileNotFoundError(
            f"Directory not found: {part_dir}"
        )

    patient_ids = sorted(
        folder.name
        for folder in part_dir.iterdir()
        if folder.is_dir()
    )

    return patient_ids


# ==========================================
# 3. CREATE SUB-SPLIT STRUCTURE
# ==========================================

def create_sub_splits():

    summary = {}

    for split_name in SPLITS:

        print(f"\nProcessing {split_name}...")

        source_split = DATASET_DIR / split_name
        output_split = SPLITTING_DIR / split_name

        split_ids = []
        summary[split_name] = {}

        for i in range(1, NUM_PARTS + 1):

            part_name = f"part_{i}"

            # Source directory
            source_part = source_split / part_name

            # Read existing patient IDs
            patient_ids = get_patient_ids(source_part)

            # Output directory
            output_part = output_split / part_name
            output_part.mkdir(
                parents=True,
                exist_ok=True
            )

            # Save patient IDs
            output_file = output_part / "patient_ids.txt"

            with open(
                output_file,
                "w",
                encoding="utf-8"
            ) as f:

                f.write("\n".join(patient_ids))

                if patient_ids:
                    f.write("\n")

            split_ids.extend(patient_ids)

            summary[split_name][part_name] = {
                "num_patients": len(patient_ids),
                "patient_ids": patient_ids
            }

            print(
                f"  {part_name}: "
                f"{len(patient_ids)} patients"
            )

        # Check duplicate IDs within each split
        if len(split_ids) != len(set(split_ids)):
            raise ValueError(
                f"Duplicate patient IDs in {split_name}"
            )

        print(
            f"Total {split_name}: {len(split_ids)} patients"
        )

    # ==========================================
    # 4. CHECK CROSS-SPLIT LEAKAGE
    # ==========================================

    all_ids = {}

    for split_name in SPLITS:

        ids = []

        for part_name in summary[split_name]:

            ids.extend(
                summary[split_name][part_name]["patient_ids"]
            )

        all_ids[split_name] = set(ids)

    for i in range(len(SPLITS)):

        for j in range(i + 1, len(SPLITS)):

            split_a = SPLITS[i]
            split_b = SPLITS[j]

            overlap = (
                all_ids[split_a] & all_ids[split_b]
            )

            if overlap:
                raise ValueError(
                    f"Data leakage between {split_a} "
                    f"and {split_b}: {overlap}"
                )

    # ==========================================
    # 5. SAVE CONFIGURATION
    # ==========================================

    config = {
        "dataset": "BraTS2021",
        "random_seed": RANDOM_SEED,
        "num_parts": NUM_PARTS,
        "splits": summary
    }

    config_file = SPLITTING_DIR / "sub_split_config.json"

    with open(
        config_file,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            config,
            f,
            indent=4,
            ensure_ascii=False
        )

    print("\nSub-splitting completed!")
    print(f"Configuration saved: {config_file}")


# ==========================================
# 6. MAIN
# ==========================================

if __name__ == "__main__":
    create_sub_splits()
