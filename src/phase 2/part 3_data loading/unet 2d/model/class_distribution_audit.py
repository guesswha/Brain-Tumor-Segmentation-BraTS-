"""
Class Distribution Audit for BraTS 2D slice training.

What this script reports
------------------------
1. Original Positive / Negative slice distribution in the training dataset.
2. Actual class distribution produced by one pass through train_loader.batch_sampler.
3. Per-patient and per-batch class distribution.
4. Unique coverage, repeated occurrences, and missing samples.
5. CSV reports:
   - class_distribution_summary.csv
   - class_distribution_by_patient.csv
   - class_distribution_by_batch.csv

Definitions
-----------
Positive slice: the selected 2D segmentation mask contains at least one
                non-zero tumor voxel.
Negative slice: the selected 2D segmentation mask contains zero tumor voxels.

This script audits the sampler as it currently behaves. It does NOT assume
that batches are balanced 2:2.
"""

from collections import Counter, defaultdict
from pathlib import Path
import csv


# ---------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------

OUTPUT_DIR = Path(__file__).resolve().parent / "class_distribution_audit"
EPOCH_TO_AUDIT = 0


def _safe_percent(numerator, denominator):
    """Return percentage safely; zero if denominator is zero."""
    return (numerator / denominator * 100.0) if denominator else 0.0


def _get_patient_id(patient_dataset, patient_idx):
    """Get a readable patient ID without loading the MRI volume again."""
    patient_ids = getattr(patient_dataset, "patient_ids", None)

    if patient_ids is not None and patient_idx < len(patient_ids):
        return str(patient_ids[patient_idx])

    return f"patient_index_{patient_idx}"


def build_slice_labels(dataset):
    """
    Build one binary label for every index in dataset.slice_index.

    Important:
    - Does not require dataset.slice_labels to exist.
    - Loads each patient only once in this labeling pass.
    - Uses the same slice_axis as BraTSSliceDataset.__getitem__.
    - Reads the segmentation mask, not the MRI image, to define the class.

    Returns
    -------
    labels : list[int]
        labels[i] is 1 for Positive and 0 for Negative.
    patient_ids_by_index : dict[int, str]
        Maps patient_idx to a readable patient ID.
    """
    if not hasattr(dataset, "slice_index"):
        raise AttributeError(
            "The training dataset must expose dataset.slice_index."
        )

    if not hasattr(dataset, "patient_dataset"):
        raise AttributeError(
            "Expected BraTSSliceDataset.patient_dataset. "
            "Cannot locate patient-level segmentation masks."
        )

    if not hasattr(dataset, "slice_axis"):
        raise AttributeError(
            "Expected BraTSSliceDataset.slice_axis to match the "
            "slice extraction axis used by __getitem__."
        )

    patient_dataset = dataset.patient_dataset
    slice_axis = dataset.slice_axis

    labels = [None] * len(dataset)
    patient_ids_by_index = {}

    # Group global slice indices by patient.
    indices_by_patient = defaultdict(list)

    for dataset_idx, item in enumerate(dataset.slice_index):
        patient_idx, slice_idx = item
        indices_by_patient[patient_idx].append(
            (dataset_idx, slice_idx)
        )

    print("\nBuilding slice labels from segmentation masks...")
    print("Patients to inspect:", len(indices_by_patient))

    for patient_number, (patient_idx, entries) in enumerate(
        indices_by_patient.items(), start=1
    ):
        # This follows the same patient-level data source used by
        # BraTSSliceDataset._load_patient(). The patient sample contains
        # both image and mask; only the mask is used for class labeling.
        sample = patient_dataset[patient_idx]

        if "mask" not in sample:
            raise KeyError(
                f"Patient index {patient_idx}: sample has no 'mask' key."
            )

        mask = sample["mask"]

        # Convert to a torch tensor only when necessary.
        try:
            import torch
            mask = torch.as_tensor(mask)
        except ImportError as exc:
            raise ImportError(
                "PyTorch is required because the dataset uses torch tensors."
            ) from exc

        if mask.ndim != 3:
            raise ValueError(
                f"Patient index {patient_idx}: expected 3D mask [D,H,W], "
                f"received shape {tuple(mask.shape)}."
            )

        patient_id = str(sample.get(
            "patient_id",
            _get_patient_id(patient_dataset, patient_idx)
        ))
        patient_ids_by_index[patient_idx] = patient_id

        for dataset_idx, slice_idx in entries:
            if slice_idx < 0 or slice_idx >= mask.shape[slice_axis]:
                raise IndexError(
                    f"Invalid slice index {slice_idx} for patient "
                    f"{patient_id}; axis {slice_axis} has size "
                    f"{mask.shape[slice_axis]}."
                )

            mask_slice = mask.select(
                dim=slice_axis,
                index=slice_idx
            )

            # Binary target used by BraTSSliceDataset.__getitem__:
            # mask_slice = (mask_slice > 0).float()
            labels[dataset_idx] = int(torch.any(mask_slice > 0).item())

        if patient_number % 50 == 0 or patient_number == len(indices_by_patient):
            print(
                f"  Labeled {patient_number:,}/"
                f"{len(indices_by_patient):,} patients..."
            )

    missing_labels = [
        idx for idx, label in enumerate(labels) if label is None
    ]
    if missing_labels:
        raise RuntimeError(
            f"Could not label {len(missing_labels)} slices. "
            f"First missing indices: {missing_labels[:10]}"
        )

    return labels, patient_ids_by_index


def _write_csv(path, fieldnames, rows):
    """Write a CSV file using UTF-8 with BOM for convenient Excel viewing."""
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_class_distribution_audit(
    train_loader,
    output_dir=OUTPUT_DIR,
    epoch=EPOCH_TO_AUDIT
):
    """
    Run class distribution audit on an existing training DataLoader.

    Parameters
    ----------
    train_loader:
        Training DataLoader configured with PatientGroupedBatchSampler.
    output_dir:
        Directory where CSV reports will be saved.
    epoch:
        Sampler epoch used to generate the audited order.
    """
    dataset = train_loader.dataset
    sampler = getattr(train_loader, "batch_sampler", None)

    if sampler is None:
        raise AttributeError(
            "train_loader has no batch_sampler. "
            "Check how the DataLoader is constructed."
        )

    if not hasattr(sampler, "__iter__"):
        raise TypeError("train_loader.batch_sampler is not iterable.")

    if hasattr(sampler, "set_epoch"):
        sampler.set_epoch(epoch)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 68)
    print("CLASS DISTRIBUTION AUDIT")
    print("=" * 68)
    print("Dataset slices:", len(dataset))
    print("Sampler:", type(sampler).__name__)
    print("Audit epoch:", epoch)

    # 1. Derive ground-truth class labels from segmentation masks.
    labels, patient_ids_by_index = build_slice_labels(dataset)

    original_class_counts = Counter(labels)
    original_positive = original_class_counts.get(1, 0)
    original_negative = original_class_counts.get(0, 0)
    original_total = len(labels)

    # 2. Iterate over sampler indices once; do not load MRI image tensors.
    sampled_indices = []
    batch_rows = []
    patient_occurrences = Counter()
    patient_unique_indices = defaultdict(set)
    patient_class_occurrences = defaultdict(Counter)
    patient_class_unique_indices = defaultdict(
        lambda: {0: set(), 1: set()}
    )

    sampled_class_occurrences = Counter()
    batch_size_counts = Counter()
    duplicate_batches = 0
    duplicate_occurrences_within_batches = 0
    mixed_patient_batches = 0
    single_patient_batches = 0
    invalid_indices = []

    print("\nAuditing sampler batches...")

    for batch_number, batch in enumerate(sampler, start=1):
        batch_indices = [int(idx) for idx in batch]
        batch_size = len(batch_indices)
        batch_size_counts[batch_size] += 1

        batch_positive = 0
        batch_negative = 0
        batch_patient_indices = []

        unique_in_batch = set(batch_indices)
        if len(unique_in_batch) < batch_size:
            duplicate_batches += 1
            duplicate_occurrences_within_batches += (
                batch_size - len(unique_in_batch)
            )

        for dataset_idx in batch_indices:
            if dataset_idx < 0 or dataset_idx >= len(dataset):
                invalid_indices.append(dataset_idx)
                continue

            label = labels[dataset_idx]
            patient_idx, slice_idx = dataset.slice_index[dataset_idx]

            sampled_indices.append(dataset_idx)
            sampled_class_occurrences[label] += 1
            patient_occurrences[patient_idx] += 1
            patient_unique_indices[patient_idx].add(dataset_idx)
            patient_class_occurrences[patient_idx][label] += 1
            patient_class_unique_indices[patient_idx][label].add(
                dataset_idx
            )
            batch_patient_indices.append(patient_idx)

            if label == 1:
                batch_positive += 1
            else:
                batch_negative += 1

        unique_patients = set(batch_patient_indices)
        if len(unique_patients) == 1:
            single_patient_batches += 1
            batch_patient_idx = next(iter(unique_patients))
            batch_patient_id = patient_ids_by_index.get(
                batch_patient_idx,
                _get_patient_id(dataset.patient_dataset, batch_patient_idx)
            )
        elif len(unique_patients) > 1:
            mixed_patient_batches += 1
            batch_patient_idx = ""
            batch_patient_id = "MIXED"
        else:
            batch_patient_idx = ""
            batch_patient_id = "EMPTY"

        batch_rows.append({
            "batch_idx": batch_number - 1,
            "batch_size": batch_size,
            "positive_slices": batch_positive,
            "negative_slices": batch_negative,
            "positive_ratio_pct": round(
                _safe_percent(batch_positive, batch_size), 4
            ),
            "negative_ratio_pct": round(
                _safe_percent(batch_negative, batch_size), 4
            ),
            "patient_idx": batch_patient_idx,
            "patient_id": batch_patient_id,
            "is_full_batch": int(
                batch_size == getattr(sampler, "batch_size", batch_size)
            ),
            "is_2_to_2_balanced": int(
                batch_size == 4
                and batch_positive == 2
                and batch_negative == 2
            )
        })

        if batch_number % 10000 == 0:
            print(f"  Audited {batch_number:,} batches...")

    # 3. Global sampling and coverage statistics.
    sampled_total = len(sampled_indices)
    sampled_unique_set = set(sampled_indices)
    sampled_unique_total = len(sampled_unique_set)
    repeated_occurrences = sampled_total - sampled_unique_total

    sampled_positive_unique = {
        idx for idx in sampled_unique_set if labels[idx] == 1
    }
    sampled_negative_unique = {
        idx for idx in sampled_unique_set if labels[idx] == 0
    }

    original_positive_indices = {
        idx for idx, label in enumerate(labels) if label == 1
    }
    original_negative_indices = {
        idx for idx, label in enumerate(labels) if label == 0
    }

    missing_indices = set(range(len(dataset))) - sampled_unique_set
    unexpected_count = len(invalid_indices)

    sampled_positive_occurrences = sampled_class_occurrences.get(1, 0)
    sampled_negative_occurrences = sampled_class_occurrences.get(0, 0)

    summary_rows = [
        {"metric": "original_total_slices", "value": original_total},
        {"metric": "original_positive_slices", "value": original_positive},
        {"metric": "original_negative_slices", "value": original_negative},
        {"metric": "original_positive_ratio_pct",
         "value": round(_safe_percent(original_positive, original_total), 4)},
        {"metric": "original_negative_ratio_pct",
         "value": round(_safe_percent(original_negative, original_total), 4)},
        {"metric": "sampled_total_occurrences", "value": sampled_total},
        {"metric": "sampled_positive_occurrences",
         "value": sampled_positive_occurrences},
        {"metric": "sampled_negative_occurrences",
         "value": sampled_negative_occurrences},
        {"metric": "sampled_positive_ratio_pct",
         "value": round(_safe_percent(sampled_positive_occurrences, sampled_total), 4)},
        {"metric": "sampled_negative_ratio_pct",
         "value": round(_safe_percent(sampled_negative_occurrences, sampled_total), 4)},
        {"metric": "sampled_unique_slices", "value": sampled_unique_total},
        {"metric": "repeated_occurrences", "value": repeated_occurrences},
        {"metric": "unique_dataset_coverage_pct",
         "value": round(_safe_percent(sampled_unique_total, original_total), 4)},
        {"metric": "positive_unique_coverage_pct",
         "value": round(_safe_percent(len(sampled_positive_unique), original_positive), 4)},
        {"metric": "negative_unique_coverage_pct",
         "value": round(_safe_percent(len(sampled_negative_unique), original_negative), 4)},
        {"metric": "missing_slices", "value": len(missing_indices)},
        {"metric": "invalid_sample_indices", "value": unexpected_count},
        {"metric": "total_batches", "value": len(batch_rows)},
        {"metric": "single_patient_batches", "value": single_patient_batches},
        {"metric": "mixed_patient_batches", "value": mixed_patient_batches},
        {"metric": "duplicate_batches", "value": duplicate_batches},
        {"metric": "duplicate_occurrences_within_batches",
         "value": duplicate_occurrences_within_batches},
        {"metric": "batches_with_exact_2_positive_2_negative",
         "value": sum(row["is_2_to_2_balanced"] for row in batch_rows)}
    ]

    # 4. Per-patient statistics.
    patient_rows = []

    original_indices_by_patient = defaultdict(list)
    for dataset_idx, (patient_idx, slice_idx) in enumerate(dataset.slice_index):
        original_indices_by_patient[patient_idx].append(dataset_idx)

    for patient_idx, original_indices in sorted(
        original_indices_by_patient.items()
    ):
        original_patient_positive = sum(
            1 for idx in original_indices if labels[idx] == 1
        )
        original_patient_negative = len(original_indices) - original_patient_positive

        unique_sampled = patient_unique_indices.get(patient_idx, set())
        unique_positive = patient_class_unique_indices[patient_idx][1]
        unique_negative = patient_class_unique_indices[patient_idx][0]

        sampled_positive_patient = patient_class_occurrences[patient_idx].get(1, 0)
        sampled_negative_patient = patient_class_occurrences[patient_idx].get(0, 0)
        sampled_occurrences_patient = patient_occurrences.get(patient_idx, 0)

        patient_id = patient_ids_by_index.get(
            patient_idx,
            _get_patient_id(dataset.patient_dataset, patient_idx)
        )

        patient_rows.append({
            "patient_idx": patient_idx,
            "patient_id": patient_id,
            "original_slices": len(original_indices),
            "original_positive_slices": original_patient_positive,
            "original_negative_slices": original_patient_negative,
            "original_positive_ratio_pct": round(
                _safe_percent(original_patient_positive, len(original_indices)), 4
            ),
            "sampled_occurrences": sampled_occurrences_patient,
            "sampled_positive_occurrences": sampled_positive_patient,
            "sampled_negative_occurrences": sampled_negative_patient,
            "sampled_unique_slices": len(unique_sampled),
            "sampled_unique_positive": len(unique_positive),
            "sampled_unique_negative": len(unique_negative),
            "repeated_occurrences": (
                sampled_occurrences_patient - len(unique_sampled)
            ),
            "unique_coverage_pct": round(
                _safe_percent(len(unique_sampled), len(original_indices)), 4
            ),
            "positive_unique_coverage_pct": round(
                _safe_percent(len(unique_positive), original_patient_positive), 4
            ),
            "negative_unique_coverage_pct": round(
                _safe_percent(len(unique_negative), original_patient_negative), 4
            )
        })

    # 5. Write CSV files.
    _write_csv(
        output_dir / "class_distribution_summary.csv",
        ["metric", "value"],
        summary_rows
    )

    patient_fields = [
        "patient_idx", "patient_id",
        "original_slices", "original_positive_slices",
        "original_negative_slices", "original_positive_ratio_pct",
        "sampled_occurrences", "sampled_positive_occurrences",
        "sampled_negative_occurrences", "sampled_unique_slices",
        "sampled_unique_positive", "sampled_unique_negative",
        "repeated_occurrences", "unique_coverage_pct",
        "positive_unique_coverage_pct", "negative_unique_coverage_pct"
    ]
    _write_csv(
        output_dir / "class_distribution_by_patient.csv",
        patient_fields,
        patient_rows
    )

    batch_fields = [
        "batch_idx", "batch_size", "positive_slices", "negative_slices",
        "positive_ratio_pct", "negative_ratio_pct", "patient_idx",
        "patient_id", "is_full_batch", "is_2_to_2_balanced"
    ]
    _write_csv(
        output_dir / "class_distribution_by_batch.csv",
        batch_fields,
        batch_rows
    )

    # 6. Print concise report.
    print("\n" + "=" * 68)
    print("CLASS DISTRIBUTION RESULTS")
    print("=" * 68)
    print(
        f"Original dataset : {original_total:,} slices | "
        f"Positive={original_positive:,} "
        f"({_safe_percent(original_positive, original_total):.2f}%) | "
        f"Negative={original_negative:,} "
        f"({_safe_percent(original_negative, original_total):.2f}%)"
    )
    print(
        f"Sampler output   : {sampled_total:,} occurrences | "
        f"Positive={sampled_positive_occurrences:,} "
        f"({_safe_percent(sampled_positive_occurrences, sampled_total):.2f}%) | "
        f"Negative={sampled_negative_occurrences:,} "
        f"({_safe_percent(sampled_negative_occurrences, sampled_total):.2f}%)"
    )
    print(
        f"Unique coverage  : {sampled_unique_total:,}/{original_total:,} "
        f"({_safe_percent(sampled_unique_total, original_total):.2f}%)"
    )
    print(
        f"Class coverage   : Positive="
        f"{_safe_percent(len(sampled_positive_unique), original_positive):.2f}% | "
        f"Negative="
        f"{_safe_percent(len(sampled_negative_unique), original_negative):.2f}%"
    )
    print(
        f"Batches          : {len(batch_rows):,} | "
        f"Single-patient={single_patient_batches:,} | "
        f"Mixed-patient={mixed_patient_batches:,}"
    )
    print(
        f"2:2 batches      : "
        f"{sum(row['is_2_to_2_balanced'] for row in batch_rows):,}"
    )
    print("\nCSV reports saved to:", output_dir.resolve())

    return {
        "summary": summary_rows,
        "patient_rows": patient_rows,
        "batch_rows": batch_rows,
        "output_dir": output_dir
    }


def main():
    """
    Entry point.

    train.py must expose:
        build_dataloaders() -> (train_loader, val_loader, test_loader)

    The currently inspected train.py only contains imports, so add or connect
    your existing build_dataloaders() implementation before running this
    entry point.
    """
    try:
        from train import build_dataloaders
    except ImportError as exc:
        raise ImportError(
            "Could not import build_dataloaders from train.py. "
            "Your current train.py must define build_dataloaders() or you "
            "must call run_class_distribution_audit(train_loader) from the "
            "script that already creates the DataLoader."
        ) from exc

    train_loader, _, _ = build_dataloaders()

    run_class_distribution_audit(
        train_loader=train_loader,
        output_dir=OUTPUT_DIR,
        epoch=EPOCH_TO_AUDIT
    )


if __name__ == "__main__":
    main()
