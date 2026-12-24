#Minh

import random
import json
import shutil
from pathlib import Path

RANDOM_SEED = 42

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

ROOT_DIR = Path(__file__).resolve().parents[2]

DATASET_DIR = ROOT_DIR / "dataset"
INPUT_FILE = ROOT_DIR / "dataset_sim.txt"

OUTPUT_DIR = ROOT_DIR / "dataset_splitting"


with open(INPUT_FILE, "r", encoding="utf-8") as f:
    patient_ids = [
        line.strip()
        for line in f
        if line.strip()
    ]

assert len(patient_ids) == len(set(patient_ids)), \
    "Duplicate patient IDs detected!"

TOTAL_PATIENTS = len(patient_ids)

print(f"Total patients: {TOTAL_PATIENTS}")


rng = random.Random(RANDOM_SEED)
rng.shuffle(patient_ids)

train_size = int(TOTAL_PATIENTS * TRAIN_RATIO)
val_size = int(TOTAL_PATIENTS * VAL_RATIO)

train_ids = patient_ids[:train_size]

val_ids = patient_ids[
    train_size:train_size + val_size
]

test_ids = patient_ids[
    train_size + val_size:
]


train_dir = DATASET_DIR / "train"
val_dir = DATASET_DIR / "validation"
test_dir = DATASET_DIR / "test"

for directory in [train_dir, val_dir, test_dir]:
    directory.mkdir(parents=True, exist_ok=True)

split_dirs = {
    "train": train_dir,
    "validation": val_dir,
    "test": test_dir
}

search_dirs = [
    p for p in DATASET_DIR.iterdir()
    if p.is_dir()
    and p.name not in ["train", "validation", "test"]
]

search_dirs.extend([
    train_dir,
    val_dir,
    test_dir
])


patient_locations = {}

missing_ids = []
duplicate_ids = []

for patient_id in patient_ids:

    locations = [
        directory / patient_id
        for directory in search_dirs
        if (directory / patient_id).is_dir()
    ]

    if len(locations) == 0:
        missing_ids.append(patient_id)

    elif len(locations) > 1:
        duplicate_ids.append(patient_id)

    else:
        patient_locations[patient_id] = locations[0]


if missing_ids:
    print("\nMissing patient folders:")
    for patient_id in missing_ids:
        print(patient_id)

    raise FileNotFoundError(
        f"{len(missing_ids)} patient folders not found!"
    )

if duplicate_ids:
    raise RuntimeError(
        f"Duplicate patient folders found: {duplicate_ids}"
    )

print("All patient folders located successfully!")


def move_patients(patient_list, destination_dir):

    moved = 0
    skipped = 0

    for patient_id in patient_list:

        source = patient_locations[patient_id]
        destination = destination_dir / patient_id

        
        if source == destination:
            skipped += 1
            continue

        
        shutil.move(str(source), str(destination))

        moved += 1

    print(
        f"{destination_dir.name}: "
        f"{len(patient_list)} patients | "
        f"Moved: {moved} | Already placed: {skipped}"
    )


move_patients(train_ids, train_dir)
move_patients(val_ids, val_dir)
move_patients(test_ids, test_dir)


OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def save_ids(filename, ids):

    output_file = OUTPUT_DIR / filename

    with open(output_file, "w", encoding="utf-8") as f:
        f.write("\n".join(ids) + "\n")


save_ids("train.txt", train_ids)
save_ids("validation.txt", val_ids)
save_ids("test.txt", test_ids)


split_config = {
    "dataset": "BraTS2021",
    "random_seed": RANDOM_SEED,
    "split_method": "patient_level",
    "train_ratio": TRAIN_RATIO,
    "val_ratio": VAL_RATIO,
    "test_ratio": TEST_RATIO,
    "total_patients": TOTAL_PATIENTS,
    "train_patients": len(train_ids),
    "validation_patients": len(val_ids),
    "test_patients": len(test_ids)
}

with open(
    OUTPUT_DIR / "split_config.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(split_config, f, indent=4)


for name, directory, ids in [
    ("train", train_dir, train_ids),
    ("validation", val_dir, val_ids),
    ("test", test_dir, test_ids)
]:

    actual_ids = {
        p.name for p in directory.iterdir()
        if p.is_dir()
    }

    expected_ids = set(ids)

    assert actual_ids == expected_ids, (
        f"{name} folder verification failed!"
    )

assert len(set(train_ids) & set(val_ids)) == 0
assert len(set(train_ids) & set(test_ids)) == 0
assert len(set(val_ids) & set(test_ids)) == 0

assert (
    len(train_ids) + len(val_ids) + len(test_ids)
    == TOTAL_PATIENTS
)

print("\nDataset splitting completed successfully!")
print("-----------------------------------------")
print(f"Total patients : {TOTAL_PATIENTS}")
print(f"Training       : {len(train_ids)}")
print(f"Validation     : {len(val_ids)}")
print(f"Testing        : {len(test_ids)}")
print("-----------------------------------------")
print(f"Output directory: {OUTPUT_DIR}")