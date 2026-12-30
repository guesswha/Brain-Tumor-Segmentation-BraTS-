import numpy as np
import nibabel as nib
import torch

from torch.utils.data import Dataset
from pathlib import Path
from torch.utils.data import DataLoader
from torch.utils.data import ConcatDataset

#read patient list
def load_patient_ids(split_file):

    with open(split_file, "r") as f:
        patient_ids = [
            line.strip()
            for line in f
            if line.strip()
        ]

    return patient_ids

#load samples
# def load_nifti(file_path):

#     img = nib.load(str(file_path))

#     volume = img.get_fdata(
#         dtype=np.float32
#     )

#     return volume

#build dataset class
class BraTSDataset(Dataset):

    def __init__(
        self,
        type,
        part,
        patient_ids,
        processed_dir,
        raw_dir
    ):

        self.type = type
        self.part = part
        self.patient_ids = patient_ids
        self.processed_dir = Path(processed_dir)
        self.raw_dir = Path(raw_dir)

    def __len__(self):

        return len(self.patient_ids)

    def load_nifti(self, file_path):
    
            if not file_path.exists():
                raise FileNotFoundError(file_path)
    
            img = nib.load(str(file_path))
    
            volume = img.get_fdata(
                dtype=np.float32
            )
    
            if volume.ndim != 3:
                raise ValueError(
                    f"Expected 3D volume: {file_path}"
                )
    
            if not np.isfinite(volume).all():
                raise ValueError(
                    f"NaN or Inf found: {file_path}"
                )
    
            return volume, img   

    def __getitem__(self, index):

        patient_id = self.patient_ids[index]

        patient_processed_dir = (
            self.processed_dir / self.type/ self.part / patient_id
        )

        patient_raw_dir = (
            self.raw_dir / self.type / self.part / patient_id
        )

        # Load MRI modalities
        modalities = ["t1", "t1ce", "t2", "flair"]

        volumes = []
        reference_shape = None

        for modality in modalities:

            file_path = (
                patient_processed_dir / f"{patient_id}_{modality}.nii.gz"
            )

            volume, img = self.load_nifti(file_path)

            if reference_shape is None:
                reference_shape = volume.shape
                reference_affine = img.affine

            else:
                if volume.shape != reference_shape:
                    raise ValueError(
                        f"Shape mismatch: {patient_id}"
                    )

                if not np.allclose(
                    img.affine,
                    reference_affine,
                    atol=1e-4
                ):
                    raise ValueError(
                        f"Affine mismatch: {patient_id}"
                    )

            volumes.append(volume)

        # Stack modalities
        image = np.stack(
            volumes,
            axis=0
        )

        # Load segmentation mask
        mask_path = (
            patient_raw_dir
            / f"{patient_id}_seg.nii.gz"
        )

        mask, mask_img = self.load_nifti(
            mask_path
        )

        if mask.shape != reference_shape:
            raise ValueError(
                f"Mask shape mismatch: {patient_id}"
            )

        if not np.allclose(
            mask_img.affine,
            reference_affine,
            atol=1e-4
        ):
            raise ValueError(
                f"Mask affine mismatch: {patient_id}"
            )

        # Check original label values
        valid_labels = {0, 1, 2, 4}

        if not set(np.unique(mask)).issubset(
            valid_labels
        ):
            raise ValueError(
                f"Unexpected labels: {patient_id}"
            )

        # Convert to PyTorch tensors
        image = torch.from_numpy(
            image.astype(np.float32)
        )

        mask = torch.from_numpy(
            mask.astype(np.int64)
        )

        return {
            "image": image,
            "mask": mask,
            "patient_id": patient_id
        }

def create_dataloaders(
    part,
    processed_dir,
    raw_dir,
    splits_dir,
    batch_size=1,
    num_workers=0
):

    train_ids = load_patient_ids(
        Path(splits_dir) / "train" / f"train_{part}.txt"
    )

    validation_ids = load_patient_ids(
        Path(splits_dir) / "validation" / f"validation_{part}.txt"
    )

    test_ids = load_patient_ids(
        Path(splits_dir) / "test" / f"test_{part}.txt"
    )

    train_dataset = BraTSDataset(
        "train",
        part,
        train_ids,
        processed_dir,
        raw_dir
    )

    validation_dataset = BraTSDataset(
        "validation",
        part,
        validation_ids,
        processed_dir,
        raw_dir
    )

    test_dataset = BraTSDataset(
        "test",
        part,
        test_ids,
        processed_dir,
        raw_dir
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    return train_loader, validation_loader, test_loader


def create_merged_dataloaders(
    processed_dir,
    raw_dir,
    splits_dir,
    batch_size=1,
    num_workers=0,
    num_parts=5
):
    """
    Merge 5 dataset parts into:
    - One training dataset
    - One validation dataset
    - One test dataset
    """

    train_datasets = []
    validation_datasets = []
    test_datasets = []

    all_train_ids = []
    all_validation_ids = []
    all_test_ids = []

    for part_idx in range(1, num_parts + 1):

        part = f"part_{part_idx}"

        # Load patient IDs
        train_ids = load_patient_ids(
            Path(splits_dir) / "train"
            / f"train_{part}.txt"
        )

        validation_ids = load_patient_ids(
            Path(splits_dir) / "validation"
            / f"validation_{part}.txt"
        )

        test_ids = load_patient_ids(
            Path(splits_dir) / "test"
            / f"test_{part}.txt"
        )

        # Collect IDs for global verification
        all_train_ids.extend(train_ids)
        all_validation_ids.extend(validation_ids)
        all_test_ids.extend(test_ids)

        # Create datasets for this part
        train_datasets.append(
            BraTSDataset(
                "train",
                part,
                train_ids,
                processed_dir,
                raw_dir
            )
        )

        validation_datasets.append(
            BraTSDataset(
                "validation",
                part,
                validation_ids,
                processed_dir,
                raw_dir
            )
        )

        test_datasets.append(
            BraTSDataset(
                "test",
                part,
                test_ids,
                processed_dir,
                raw_dir
            )
        )

    # =================================
    # GLOBAL DATA INTEGRITY CHECKS
    # =================================

    assert len(all_train_ids) == len(set(all_train_ids)), (
        "Duplicate patient IDs in training parts!"
    )

    assert len(all_validation_ids) == len(
        set(all_validation_ids)
    ), "Duplicate patient IDs in validation parts!"

    assert len(all_test_ids) == len(set(all_test_ids)), (
        "Duplicate patient IDs in test parts!"
    )

    train_set = set(all_train_ids)
    validation_set = set(all_validation_ids)
    test_set = set(all_test_ids)

    assert not (train_set & validation_set), (
        "Train-validation leakage detected!"
    )

    assert not (train_set & test_set), (
        "Train-test leakage detected!"
    )

    assert not (validation_set & test_set), (
        "Validation-test leakage detected!"
    )

    # =================================
    # MERGE DATASETS
    # =================================

    merged_train_dataset = ConcatDataset(
        train_datasets
    )

    merged_validation_dataset = ConcatDataset(
        validation_datasets
    )

    merged_test_dataset = ConcatDataset(
        test_datasets
    )

    # =================================
    # CREATE DATALOADERS
    # =================================

    train_loader = DataLoader(
        merged_train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers
    )

    validation_loader = DataLoader(
        merged_validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    test_loader = DataLoader(
        merged_test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    print("\n===== MERGED DATASET SUMMARY =====")

    print("Training patients:", len(merged_train_dataset))
    print("Validation patients:", len(merged_validation_dataset))
    print("Test patients:", len(merged_test_dataset))

    print("Total patients:",
          len(merged_train_dataset)
          + len(merged_validation_dataset)
          + len(merged_test_dataset))

    print("Data leakage check: PASSED")

    return train_loader, validation_loader, test_loader
