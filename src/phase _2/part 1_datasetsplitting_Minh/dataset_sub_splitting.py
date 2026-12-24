#Minh

import random
import json
import shutil
from pathlib import Path

RANDOM_SEED = 42
NUM_PARTS = 5

ROOT_DIR = Path(__file__).resolve().parents[2]
DATASET_DIR = ROOT_DIR / "dataset"

SPLITS = ["train", "validation", "test"]

# Chia bệnh nhân thành 5 phần
def split_patients(patient_ids, num_parts, seed):

    patient_ids = sorted(patient_ids)

    rng = random.Random(seed)
    rng.shuffle(patient_ids)

    # phân bổ bệnh nhân vào các phần
    parts = [[] for _ in range(num_parts)]

    for i, patient_id in enumerate(patient_ids):
        parts[i % num_parts].append(patient_id)

    return parts

all_config = {}

for split_name in SPLITS:

    print(f"\nProcessing {split_name}...")

    split_dir = DATASET_DIR / split_name

    if not split_dir.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {split_dir}"
        )

    # tránh ghi đè các phần đã tồn tại
    existing_parts = [
        split_dir / f"part_{i}"
        for i in range(1, NUM_PARTS + 1)
    ]

    if any(p.exists() for p in existing_parts):
        raise RuntimeError(
            f"Part folders already exist in {split_name}. "
            "Check the current dataset before running again."
        )

    # đọc danh sách bệnh nhân từ thư mục
    patient_dirs = sorted([
        p for p in split_dir.iterdir()
        if p.is_dir()
    ])

    patient_ids = [p.name for p in patient_dirs]

    if not patient_ids:
        raise ValueError(
            f"No patient folders found in {split_name}"
        )

    # chia bệnh nhân thành 5 phần
    parts = split_patients(
        patient_ids,
        NUM_PARTS,
        RANDOM_SEED
    )

    # tạo folder cho từng phần và di chuyển bệnh nhân vào đó
    for i, part_ids in enumerate(parts, start=1):

        part_dir = split_dir / f"part_{i}"
        part_dir.mkdir(parents=True, exist_ok=True)

        for patient_id in part_ids:

            source = split_dir / patient_id
            destination = part_dir / patient_id

            if not source.is_dir():
                raise FileNotFoundError(
                    f"Patient not found: {patient_id}"
                )

            shutil.move(
                str(source),
                str(destination)
            )

        print(
            f"{split_name}/part_{i}: "
            f"{len(part_ids)} patients"
        )

    # Lưu IDs của từng bệnh nhân cho từng phần
    all_config[split_name] = {
        f"part_{i}": part
        for i, part in enumerate(parts, start=1)
    }

    # check kết quả chia bệnh nhân
    for i, part_ids in enumerate(parts, start=1):

        part_dir = split_dir / f"part_{i}"

        actual_ids = {
            p.name for p in part_dir.iterdir()
            if p.is_dir()
        }

        assert actual_ids == set(part_ids), (
            f"Verification failed: {split_name}/part_{i}"
        )

    assert sum(len(part) for part in parts) == len(patient_ids)

#lưu cấu hình
OUTPUT_DIR = ROOT_DIR / "dataset_splitting"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with open(
    OUTPUT_DIR / "sub_split_config.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(all_config, f, indent=4)
    
#tổng hợp kết quả chia bệnh nhân

print("\n" + "=" * 45)
print("DATASET SUB-SPLITTING COMPLETED!")
print("=" * 45)

for split_name in SPLITS:

    print(f"\n{split_name.upper()}")

    for i in range(1, NUM_PARTS + 1):

        count = len(
            all_config[split_name][f"part_{i}"]
        )

        print(f"Part {i}: {count} patients")

print("\nAll datasets verified successfully!")