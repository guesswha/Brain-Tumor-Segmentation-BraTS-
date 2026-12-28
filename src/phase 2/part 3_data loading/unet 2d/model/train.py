
# ============================================================
# train.py
# 2D U-Net Training Pipeline for BraTS 2021
# ============================================================

import sys
import csv
import time
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torch.optim import Adam


# ============================================================
# 1. PROJECT PATHS
# ============================================================

MODEL_DIR = Path(__file__).resolve().parent

# Project structure:
# code/
#   src/
#     phase 2/
#       part 3_data loading/
#         data_loading.py
#         unet 2d/
#           model/
#             train.py

DATA_LOADING_DIR = MODEL_DIR.parents[1]

PROJECT_ROOT = MODEL_DIR.parents[4]

sys.path.insert(0, str(DATA_LOADING_DIR))
sys.path.insert(0, str(MODEL_DIR))


# ============================================================
# 2. IMPORT EXISTING MODULES
# ============================================================

from data_loading import create_merged_dataloaders

from unet2d import UNet2D

from slice_dataset import BraTSSliceDataset

from sampler import PatientGroupedBatchSampler

from torch.utils.data import DataLoader

# ============================================================
# 3. CONFIGURATION
# ============================================================

SEED = 42

BATCH_SIZE = 4
NUM_WORKERS = 0
PIN_MEMORY = True

EPOCHS = 30  # Total target epoch; resume continues until this epoch

LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5

PATIENCE = 7
EARLY_STOPPING_ENABLED = False

USE_AMP = False

DEBUG_DATA = False

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# 4. PATH CONFIGURATION
# ============================================================

PROCESSED_DIR = PROJECT_ROOT / "processed_dataset"

RAW_DIR = PROJECT_ROOT / "dataset"

SPLITS_DIR = PROJECT_ROOT / "dataset_splitting"

RESULT_DIR = MODEL_DIR / "result"

CHECKPOINT_DIR = MODEL_DIR / "check point"

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

CHECKPOINT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


BEST_CHECKPOINT = CHECKPOINT_DIR / "best_model.pth"

LAST_CHECKPOINT = CHECKPOINT_DIR / "last_checkpoint.pth"

HISTORY_FILE = RESULT_DIR / "training_history.csv"


# ============================================================
# 5. REPRODUCIBILITY
# ============================================================

def set_seed(seed=42):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)


# ============================================================
# 6. LOSS FUNCTION
# ============================================================

class BCEDiceLoss(nn.Module):

    def __init__(self, smooth=1e-6):

        super().__init__()

        self.bce = nn.BCEWithLogitsLoss()

        self.smooth = smooth

    def forward(self, logits, targets):

        # Binary Cross Entropy
        bce_loss = self.bce(logits, targets)

        # Convert logits to probabilities
        probabilities = torch.sigmoid(logits)

        # Flatten spatial dimensions
        probabilities = probabilities.flatten(start_dim=1)

        targets = targets.flatten(start_dim=1)

        # Dice coefficient
        intersection = (
            probabilities * targets
        ).sum(dim=1)

        denominator = (
            probabilities.sum(dim=1)
            + targets.sum(dim=1)
        )

        dice_score = (
            2.0 * intersection + self.smooth
        ) / (
            denominator + self.smooth
        )

        dice_loss = 1.0 - dice_score.mean()

        # Combined loss
        total_loss = bce_loss + dice_loss

        return total_loss


# ============================================================
# 7. DICE METRIC
# ============================================================

def calculate_dice(logits, targets, smooth=1e-6):

    probabilities = torch.sigmoid(logits)

    predictions = (
        probabilities >= 0.5
    ).float()

    predictions = predictions.flatten(start_dim=1)

    targets = targets.flatten(start_dim=1)

    intersection = (
        predictions * targets
    ).sum(dim=1)

    denominator = (
        predictions.sum(dim=1)
        + targets.sum(dim=1)
    )

    dice = (
        2.0 * intersection + smooth
    ) / (
        denominator + smooth
    )

    return dice.mean()


# ============================================================
# 8. TRAINING FUNCTION
# ============================================================

def train_one_epoch(
    model,
    train_loader,
    criterion,
    optimizer,
    scaler,
    device
):

    model.train()

    total_loss = 0.0

    total_dice = 0.0

    total_samples = 0

    start_time = time.perf_counter()

    for batch_idx, batch in enumerate(train_loader):

        # ----------------------------------------------------
        # Get batch
        # ----------------------------------------------------

        images = batch["image"]

        masks = batch["mask"]

        # ----------------------------------------------------
        # CPU -> GPU transfer
        # ----------------------------------------------------

        images = images.to(
            device,
            non_blocking=True
        )

        masks = masks.to(
            device,
            non_blocking=True
        )

        # Ensure correct data types
        images = images.float()

        masks = masks.float()

        # ----------------------------------------------------
        # Input data validation
        # ----------------------------------------------------

        # Always check NaN and Inf
        if not torch.isfinite(images).all():
            raise ValueError(
                "Training images contain NaN or Inf!"
            )

        if not torch.isfinite(masks).all():
            raise ValueError(
                "Training masks contain NaN or Inf!"
            )

        # ----------------------------------------------------
        # Optional debug information
        # ----------------------------------------------------

        if DEBUG_DATA:

            print(
                f"Image range: "
                f"[{images.min().item():.4f}, "
                f"{images.max().item():.4f}]"
            )

            print(
                f"Mask unique values: "
                f"{torch.unique(masks).tolist()}"
            )

        # ----------------------------------------------------
        # Validate input
        # ----------------------------------------------------

        if images.ndim != 4 or images.shape[1] != 4:

            raise ValueError(
                f"Invalid image shape: {images.shape}"
            )

        if masks.ndim != 4 or masks.shape[1] != 1:

            raise ValueError(
                f"Invalid mask shape: {masks.shape}"
            )

        # ----------------------------------------------------
        # Clear gradients
        # ----------------------------------------------------

        optimizer.zero_grad(set_to_none=True)

        # Save initial model weight for update verification
        first_param = next(model.parameters())
        weight_before = first_param.detach().clone()

        # ----------------------------------------------------
        # Forward propagation
        # ----------------------------------------------------

        with torch.cuda.amp.autocast(
            enabled=(scaler.is_enabled())
        ):

            logits = model(images)

            if not torch.isfinite(logits).all():
                raise ValueError(
                    "Model logits contain NaN or Inf!"
                )

            loss = criterion(logits, masks)

            if not torch.isfinite(loss):
                raise ValueError(
                    f"Loss is NaN or Inf! "
                    f"Batch: {batch_idx}"
                )

            if logits.shape != masks.shape:

                raise ValueError(
                    f"Output shape {logits.shape} "
                    f"does not match mask shape {masks.shape}"
                )

        # ----------------------------------------------------
        # Backpropagation
        # ----------------------------------------------------

        scaler.scale(loss).backward()

        # Unscale gradients before checking (important for AMP)
        if scaler.is_enabled():
            scaler.unscale_(optimizer)

        # Check gradients
        valid_gradients = False

        for name, param in model.named_parameters():

            if param.grad is not None:

                if not torch.isfinite(param.grad).all():
                    raise ValueError(
                    f"Invalid gradient detected: {name}"
                    )

                valid_gradients = True

        if not valid_gradients:
            raise RuntimeError(
                "No gradients were generated!"
            )

        # ----------------------------------------------------
        # Optimizer update
        # ----------------------------------------------------

        scaler.step(optimizer)

        scaler.update()

        # ----------------------------------------------------
        # Verify model weights were updated
        # ----------------------------------------------------

        weight_after = first_param.detach()

        if torch.equal(weight_before, weight_after):
            raise RuntimeError(
                "Model weights were not updated!"
            )

        # ----------------------------------------------------
        # Calculate metrics
        # ----------------------------------------------------

        batch_size = images.size(0)

        dice = calculate_dice(
            logits.detach(),
            masks
        )

        total_loss += loss.item() * batch_size

        total_dice += dice.item() * batch_size

        total_samples += batch_size

        # ----------------------------------------------------
        # Progress
        # ----------------------------------------------------

        if (batch_idx + 1) % 100 == 0:

            print(
                f"Batch [{batch_idx + 1}/"
                f"{len(train_loader)}] "
                f"Loss: {loss.item():.4f} "
                f"Dice: {dice.item():.4f}"
            )

    epoch_time = time.perf_counter() - start_time

    average_loss = total_loss / total_samples

    average_dice = total_dice / total_samples

    return average_loss, average_dice, epoch_time


# ============================================================
# 9. VALIDATION FUNCTION
# ============================================================

def validate(
    model,
    validation_loader,
    criterion,
    device
):

    model.eval()

    total_loss = 0.0

    total_dice = 0.0

    total_samples = 0

    with torch.inference_mode():

        for batch in validation_loader:

            images = batch["image"]

            masks = batch["mask"]

            images = images.to(
                device,
                non_blocking=True
            ).float()

            masks = masks.to(
                device,
                non_blocking=True
            ).float()

            with torch.cuda.amp.autocast(
                enabled=(device.type == "cuda" and USE_AMP)
            ):

                logits = model(images)

                loss = criterion(
                    logits,
                    masks
                )

            dice = calculate_dice(
                logits,
                masks
            )

            batch_size = images.size(0)

            total_loss += loss.item() * batch_size

            total_dice += dice.item() * batch_size

            total_samples += batch_size

    average_loss = total_loss / total_samples

    average_dice = total_dice / total_samples

    return average_loss, average_dice


# ============================================================
# 10. CHECKPOINT FUNCTION
# ============================================================

def save_checkpoint(
    path, model, optimizer, scaler, epoch, train_loss,
    validation_loss, validation_dice, best_validation_loss,
    epochs_without_improvement
):
    """Save all state needed to resume at the next epoch."""
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "train_loss": train_loss,
        "validation_loss": validation_loss,
        "validation_dice": validation_dice,
        "best_validation_loss": best_validation_loss,
        "epochs_without_improvement": epochs_without_improvement,
        "seed": SEED,
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    torch.save(checkpoint, path)


def load_checkpoint(path, model, optimizer, scaler, device):
    """Load both new checkpoints and the user's earlier checkpoint format."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    if "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if "scaler_state_dict" in ckpt:
        scaler.load_state_dict(ckpt["scaler_state_dict"])
    if ckpt.get("python_rng_state") is not None:
        random.setstate(ckpt["python_rng_state"])
    if ckpt.get("numpy_rng_state") is not None:
        np.random.set_state(ckpt["numpy_rng_state"])
    if ckpt.get("torch_rng_state") is not None:
        torch.set_rng_state(ckpt["torch_rng_state"].cpu())
    # Restore CUDA RNG states safely
    if ckpt.get("cuda_rng_state_all") is not None and torch.cuda.is_available():

        cuda_rng_states = ckpt["cuda_rng_state_all"]

        # Ensure RNG states are stored as CPU ByteTensors
        cuda_rng_states = [
            torch.as_tensor(
                state,
                dtype=torch.uint8,
                device="cpu"
            )
            for state in cuda_rng_states
        ]

        torch.cuda.set_rng_state_all(cuda_rng_states)
    completed = int(ckpt.get("epoch", 0))
    best = float(ckpt.get("best_validation_loss", ckpt.get("validation_loss", float("inf"))))
    patience_count = int(ckpt.get("epochs_without_improvement", 0))
    return completed, best, patience_count, ckpt


# ============================================================
# 11. BUILD DATALOADERS
# ============================================================

def build_dataloaders():

    print("\n===== BUILD PATIENT-LEVEL DATALOADERS =====")

    # --------------------------------------------------------
    # 1. Load merged patient-level datasets
    # --------------------------------------------------------

    patient_train_loader, patient_validation_loader, patient_test_loader = (
        create_merged_dataloaders(
            processed_dir=PROCESSED_DIR,
            raw_dir=RAW_DIR,
            splits_dir=SPLITS_DIR,
            batch_size=1,
            num_workers=0
        )
    )

    # Extract patient-level datasets
    train_patient_dataset = patient_train_loader.dataset
    validation_patient_dataset = patient_validation_loader.dataset
    test_patient_dataset = patient_test_loader.dataset

    print("\n===== CONVERT TO 2D SLICE DATASETS =====")

    # --------------------------------------------------------
    # 2. Convert patient-level datasets into 2D slices
    # --------------------------------------------------------

    train_slice_dataset = BraTSSliceDataset(
        patient_dataset=train_patient_dataset,
        slice_axis=2,
        tumor_only=False,
        cache_size=1
    )

    validation_slice_dataset = BraTSSliceDataset(
        patient_dataset=validation_patient_dataset,
        slice_axis=2,
        tumor_only=False,
        cache_size=1
    )

    test_slice_dataset = BraTSSliceDataset(
        patient_dataset=test_patient_dataset,
        slice_axis=2,
        tumor_only=False,
        cache_size=1
    )

    print("\n===== CREATE TRAINING SAMPLER =====")

    # --------------------------------------------------------
    # 3. Patient-grouped batch sampler
    # --------------------------------------------------------

    train_batch_sampler = PatientGroupedBatchSampler(
        dataset=train_slice_dataset,
        batch_size=BATCH_SIZE,
        shuffle_patients=True,
        shuffle_slices=True,
        seed=SEED,
        drop_last=False
    )

    # --------------------------------------------------------
    # 4. Create 2D DataLoaders
    # --------------------------------------------------------

    train_loader = DataLoader(
        train_slice_dataset,
        batch_sampler=train_batch_sampler,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY
    )

    validation_loader = DataLoader(
        validation_slice_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY
    )

    test_loader = DataLoader(
        test_slice_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY
    )

    # --------------------------------------------------------
    # 5. Print dataset summary
    # --------------------------------------------------------

    print("\n===== 2D DATALOADER SUMMARY =====")

    print("Training patients:", len(train_patient_dataset))
    print("Validation patients:", len(validation_patient_dataset))
    print("Test patients:", len(test_patient_dataset))

    print("\nTraining slices:", len(train_slice_dataset))
    print("Validation slices:", len(validation_slice_dataset))
    print("Test slices:", len(test_slice_dataset))

    print("\nTraining batches:", len(train_loader))
    print("Validation batches:", len(validation_loader))
    print("Test batches:", len(test_loader))

    print("\n2D DataLoaders created successfully!")

    return train_loader, validation_loader, test_loader

# ============================================================
# 12. MAIN TRAINING PIPELINE
# ============================================================

def main():
    """Automatically resume from LAST_CHECKPOINT if it exists.

    EPOCHS is the total target epoch. If checkpoint is at epoch 4 and
    EPOCHS=30, this run executes epochs 5 through 30.
    """
    set_seed(SEED)
    print("\n===================================")
    print("       2D U-NET AUTO-RESUME TRAINING")
    print("===================================")
    print("Device:", DEVICE)
    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    train_loader, validation_loader, _ = build_dataloaders()
    model = UNet2D().to(DEVICE)
    criterion = BCEDiceLoss()
    optimizer = Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scaler = torch.cuda.amp.GradScaler(enabled=(DEVICE.type == "cuda" and USE_AMP))

    start_epoch = 0
    best_validation_loss = float("inf")
    epochs_without_improvement = 0

    # Always resume the latest completed epoch when a checkpoint exists.
    if LAST_CHECKPOINT.exists():
        print("\n===== AUTOMATIC RESUME =====")
        start_epoch, best_validation_loss, epochs_without_improvement, resumed_ckpt = load_checkpoint(
            LAST_CHECKPOINT, model, optimizer, scaler, DEVICE
        )
        print(f"Resumed from completed epoch: {start_epoch}")
        print(f"Best validation loss: {best_validation_loss:.6f}")
        print(f"Epochs without improvement: {epochs_without_improvement}")
    else:
        print("No checkpoint found: initializing a new training sequence.")

    if start_epoch >= EPOCHS:
        print(f"Already reached target epoch {EPOCHS}. Increase EPOCHS to continue.")
        return

    has_history = HISTORY_FILE.exists() and HISTORY_FILE.stat().st_size > 0
    with open(HISTORY_FILE, "a", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        if not has_history:
            writer.writerow(["epoch", "train_loss", "train_dice", "validation_loss",
                             "validation_dice", "epoch_time_seconds", "learning_rate",
                             "best_validation_loss", "is_best"])
            # Seed the fresh history with the checkpoint epoch so the log is continuous.
            if start_epoch > 0:
                writer.writerow([
                    start_epoch, resumed_ckpt.get("train_loss", ""), "",
                    resumed_ckpt.get("validation_loss", ""),
                    resumed_ckpt.get("validation_dice", ""), "",
                    LEARNING_RATE, best_validation_loss, True
                ])
            csv_file.flush()

        for epoch_idx in range(start_epoch, EPOCHS):
            epoch_number = epoch_idx + 1
            print(f"\n===== EPOCH {epoch_number}/{EPOCHS} =====")
            batch_sampler = train_loader.batch_sampler
            if hasattr(batch_sampler, "set_epoch"):
                batch_sampler.set_epoch(epoch_idx)

            train_loss, train_dice, epoch_time = train_one_epoch(
                model=model, train_loader=train_loader, criterion=criterion,
                optimizer=optimizer, scaler=scaler, device=DEVICE
            )
            validation_loss, validation_dice = validate(
                model=model, validation_loader=validation_loader,
                criterion=criterion, device=DEVICE
            )

            is_best = validation_loss < best_validation_loss
            if is_best:
                best_validation_loss = validation_loss
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            current_lr = optimizer.param_groups[0]["lr"]
            writer.writerow([epoch_number, train_loss, train_dice, validation_loss,
                             validation_dice, epoch_time, current_lr,
                             best_validation_loss, is_best])
            csv_file.flush()

            # Save LAST after every completed epoch for crash recovery.
            save_checkpoint(LAST_CHECKPOINT, model, optimizer, scaler, epoch_number,
                            train_loss, validation_loss, validation_dice,
                            best_validation_loss, epochs_without_improvement)

            # BEST is updated only when validation loss improves.
            if is_best:
                save_checkpoint(BEST_CHECKPOINT, model, optimizer, scaler, epoch_number,
                                train_loss, validation_loss, validation_dice,
                                best_validation_loss, epochs_without_improvement)
                print("Best checkpoint saved!")
            else:
                print("No validation improvement:", epochs_without_improvement)

            print(f"Train Loss: {train_loss:.4f} | Train Dice: {train_dice:.4f}")
            print(f"Validation Loss: {validation_loss:.4f} | Validation Dice: {validation_dice:.4f}")
            print(f"Epoch time: {epoch_time:.2f}s")

            if EARLY_STOPPING_ENABLED and epochs_without_improvement >= PATIENCE:
                print("EARLY STOPPING ACTIVATED")
                break

    print("\nTRAINING SESSION FINISHED")
    print("Last checkpoint:", LAST_CHECKPOINT)
    print("Best checkpoint:", BEST_CHECKPOINT)
    print("Training history:", HISTORY_FILE)


if __name__ == "__main__":

    main()
