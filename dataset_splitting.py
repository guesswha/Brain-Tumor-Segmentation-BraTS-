import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ID_FILE = ROOT / "dataset_sim.txt"
SPLIT_DIR = ROOT / "dataset slitting"

# Đọc tỷ lệ và seed từ file JSON
config = json.loads((SPLIT_DIR / "split_config.json").read_text(encoding="utf-8"))

# 1. Đọc ID, mỗi dòng một bệnh nhân, bỏ dòng trống
lines = ID_FILE.read_text(encoding="utf-8-sig").splitlines()
ids = [line.strip() for line in lines if line.strip().startswith("BraTS2021_")]

if not ids:
    raise ValueError("Không đọc được ID nào từ dataset_sim.txt")
if len(ids) != len(set(ids)):
    raise ValueError("dataset_sim.txt có ID bị trùng")

# 2. Xáo trộn với seed cố định
ids.sort()
random.seed(config["random_seed"])      # 42
random.shuffle(ids)

# 3. Chia 0.7 / 0.15 / 0.15
n_train = round(len(ids) * config["train_ratio"])
n_val = round(len(ids) * config["val_ratio"])

splits = {
    "train": ids[:n_train],
    "validation": ids[n_train:n_train + n_val],
    "test": ids[n_train + n_val:],      # phần còn lại
}

# 4. Ghi ra 3 file
for name, part in splits.items():
    text = "\n".join(sorted(part)) + "\n"
    (SPLIT_DIR / f"{name}.txt").write_text(text, encoding="utf-8")
    print(f"{name}: {len(part)}")

print(f"Tổng: {len(ids)}")