import numpy as np
import nibabel as nib
import torch

from torch.utils.data import Dataset
from pathlib import Path
from torch.utils.data import DataLoader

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

