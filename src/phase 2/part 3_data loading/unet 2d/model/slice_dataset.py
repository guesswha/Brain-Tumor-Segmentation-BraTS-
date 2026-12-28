
from collections import OrderedDict, defaultdict

import torch
from torch.utils.data import Dataset

import sys
from pathlib import Path


# ============================================================
# DATA LOADING DIRECTORY
# ============================================================

DATA_LOADING_DIR = Path(__file__).resolve().parents[2]

assert DATA_LOADING_DIR.exists()

assert (DATA_LOADING_DIR / "data_loading.py").exists()

sys.path.insert(0, str(DATA_LOADING_DIR))


# ============================================================
# BRATS SLICE DATASET
# ============================================================

class BraTSSliceDataset(Dataset):

    """
    Convert patient-level 3D BraTS data
    into slice-level 2D samples.

    Expected image:
        [4, H, W, D]

    Expected mask:
        [H, W, D]

    Returned image:
        [4, H, W]

    Returned mask:
        [1, H, W]

    Slice classification:
        Positive: Contains tumor pixels
        Negative: Contains no tumor pixels
    """

    def __init__(
        self,
        patient_dataset,
        slice_axis=2,
        tumor_only=False,
        min_tumor_pixels=1,
        cache_size=1
    ):

        if slice_axis not in (0, 1, 2):
            raise ValueError("slice_axis must be 0, 1, or 2")

        if min_tumor_pixels < 1:
            raise ValueError("min_tumor_pixels must be >= 1")

        if cache_size < 0:
            raise ValueError("cache_size cannot be negative")

        self.patient_dataset = patient_dataset

        self.slice_axis = slice_axis
        self.tumor_only = tumor_only
        self.min_tumor_pixels = min_tumor_pixels
        self.cache_size = cache_size

        # LRU cache
        self.cache = OrderedDict()

        # All slice indices
        self.slice_index = []

        # Binary label for each dataset index
        self.slice_labels = []

        # Global positive / negative indices
        self.positive_indices = []
        self.negative_indices = []

        # Patient-level positive / negative indices
        self.patient_to_positive_indices = defaultdict(list)
        self.patient_to_negative_indices = defaultdict(list)

        self.patient_to_indices = defaultdict(list)

        # Build index
        self._build_slice_index()

    # ========================================================
    # LOAD PATIENT
    # ========================================================

    def _load_patient(self, patient_idx):

        # Check cache
        if patient_idx in self.cache:

            self.cache.move_to_end(patient_idx)

            return self.cache[patient_idx]

        # Load from existing BraTSDataset
        sample = self.patient_dataset[patient_idx]

        image = torch.as_tensor(
            sample["image"],
            dtype=torch.float32
        )

        mask = torch.as_tensor(
            sample["mask"]
        )

        patient_id = str(sample["patient_id"])

        # Validate image
        if image.ndim != 4:
            raise ValueError(
                f"Expected image [4,H,W,D], got {image.shape}"
            )

        if image.shape[0] != 4:
            raise ValueError(
                f"Expected 4 modalities, got {image.shape[0]}"
            )

        # Validate mask
        if mask.ndim != 3:
            raise ValueError(
                f"Expected mask [H,W,D], got {mask.shape}"
            )

        if tuple(image.shape[1:]) != tuple(mask.shape):
            raise ValueError(
                f"Image/mask mismatch: "
                f"{image.shape[1:]} vs {mask.shape}"
            )

        result = (image, mask, patient_id)

        # LRU cache
        if self.cache_size > 0:

            self.cache[patient_idx] = result

            self.cache.move_to_end(patient_idx)

            while len(self.cache) > self.cache_size:

                self.cache.popitem(last=False)

        return result

    # ========================================================
    # BUILD SLICE INDEX
    # ========================================================

    def _build_slice_index(self):

        print("\n===== BUILD SLICE INDEX =====")

        self.slice_index = []
        self.slice_labels = []

        self.positive_indices = []
        self.negative_indices = []

        self.patient_to_positive_indices = defaultdict(list)
        self.patient_to_negative_indices = defaultdict(list)
        self.patient_to_indices = defaultdict(list)

        for patient_idx in range(len(self.patient_dataset)):

            image, mask, patient_id = self._load_patient(
                patient_idx
            )

            # Derive number of slices from actual volume
            num_slices = mask.shape[self.slice_axis]

            image_num_slices = image.shape[
                1 + self.slice_axis
            ]

            if num_slices != image_num_slices:
                raise ValueError(
                    f"Slice dimension mismatch for {patient_id}"
                )

            for slice_idx in range(num_slices):

                # Extract mask slice for classification
                mask_slice = mask.select(
                    dim=self.slice_axis,
                    index=slice_idx
                )

                tumor_pixels = torch.count_nonzero(
                    mask_slice > 0
                ).item()

                is_positive = (
                    tumor_pixels >= self.min_tumor_pixels
                )

                # Optional tumor-only filtering
                if self.tumor_only and not is_positive:
                    continue

                # Global dataset index
                dataset_idx = len(self.slice_index)

                self.slice_index.append(
                    (patient_idx, slice_idx)
                )

                self.slice_labels.append(
                    int(is_positive)
                )

                self.patient_to_indices[
                    patient_idx
                ].append(dataset_idx)

                if is_positive:

                    self.positive_indices.append(dataset_idx)

                    self.patient_to_positive_indices[
                        patient_idx
                    ].append(dataset_idx)

                else:

                    self.negative_indices.append(dataset_idx)

                    self.patient_to_negative_indices[
                        patient_idx
                    ].append(dataset_idx)

        # Summary
        print("\n===== SLICE CLASSIFICATION SUMMARY =====")

        print("Patients:", len(self.patient_dataset))

        print("Total slices:", len(self.slice_index))

        print("Positive slices:", len(self.positive_indices))

        print("Negative slices:", len(self.negative_indices))

        total = len(self.slice_index)

        if total > 0:

            print(
                "Positive ratio:",
                round(len(self.positive_indices) / total, 4)
            )

            print(
                "Negative ratio:",
                round(len(self.negative_indices) / total, 4)
            )

        print("Slice index created successfully!")

    # ========================================================
    # LENGTH
    # ========================================================

    def __len__(self):

        return len(self.slice_index)

    # ========================================================
    # GET ITEM
    # ========================================================

    def __getitem__(self, index):

        patient_idx, slice_idx = self.slice_index[index]

        image, mask, patient_id = self._load_patient(
            patient_idx
        )

        # Extract 2D MRI slice
        image_slice = image.select(
            dim=1 + self.slice_axis,
            index=slice_idx
        ).contiguous()

        # Extract corresponding mask slice
        mask_slice = mask.select(
            dim=self.slice_axis,
            index=slice_idx
        ).contiguous()

        # Binary segmentation mask
        mask_slice = (mask_slice > 0).float()

        # Add channel dimension
        mask_slice = mask_slice.unsqueeze(0)

        return {
            "image": image_slice,
            "mask": mask_slice,
            "patient_id": patient_id,
            "slice_idx": slice_idx,
            "is_positive": self.slice_labels[index]
        }
