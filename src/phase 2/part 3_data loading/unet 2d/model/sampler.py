import math
from collections import defaultdict

import torch
from torch.utils.data import Sampler


class PatientGroupedBatchSampler(Sampler):
    """
    Patient-grouped, class-balanced batch sampler with cyclic coverage.

    For patients containing both classes:
        - Each batch contains positive_per_batch Positive slices.
        - Each batch contains batch_size - positive_per_batch Negative slices.
        - Every available slice in each class is used at least once
          before that class starts a new sampling cycle.
        - Minority-class slices are reused as needed to match the
          number of batches required by the majority class.

    For patients containing only one class:
        - Available slices are used once in shuffled order.
        - The final batch may be partial unless drop_last=True.

    This sampler never mixes patients within a batch.
    """

    def __init__(
        self,
        dataset,
        batch_size=4,
        shuffle_patients=True,
        shuffle_slices=True,
        seed=42,
        drop_last=False,
        positive_per_batch=None
    ):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        required_attributes = (
            "slice_index",
            "positive_indices",
            "negative_indices",
            "patient_to_positive_indices",
            "patient_to_negative_indices",
            "patient_to_indices"
        )

        for attribute in required_attributes:
            if not hasattr(dataset, attribute):
                raise AttributeError(
                    f"Dataset must have '{attribute}'. "
                    "Use the compatible BraTSSliceDataset."
                )

        if positive_per_batch is None:
            positive_per_batch = batch_size // 2

        if not 0 < positive_per_batch < batch_size:
            raise ValueError(
                "positive_per_batch must be between 0 and batch_size."
            )

        if batch_size < 2:
            raise ValueError(
                "batch_size must be at least 2 for two-class balancing."
            )

        self.dataset = dataset
        self.batch_size = batch_size
        self.positive_per_batch = positive_per_batch
        self.negative_per_batch = batch_size - positive_per_batch

        self.shuffle_patients = shuffle_patients
        self.shuffle_slices = shuffle_slices
        self.seed = seed
        self.epoch = 0
        self.drop_last = drop_last

        # Use patient-level class index lists built by BraTSSliceDataset.
        self.patient_to_positive = {
            patient_idx: list(indices)
            for patient_idx, indices
            in dataset.patient_to_positive_indices.items()
        }

        self.patient_to_negative = {
            patient_idx: list(indices)
            for patient_idx, indices
            in dataset.patient_to_negative_indices.items()
        }

        self.patient_indices = sorted(
            set(self.patient_to_positive)
            | set(self.patient_to_negative)
        )

        if not self.patient_indices:
            raise ValueError("No slices found in dataset.")

        self._validate_dataset_indices()

        print("\n===== CREATE CYCLIC BALANCED SAMPLER =====")
        print("Patients:", len(self.patient_indices))
        print("Positive slices:", len(dataset.positive_indices))
        print("Negative slices:", len(dataset.negative_indices))
        print("Batch size:", self.batch_size)
        print("Positive per batch:", self.positive_per_batch)
        print("Negative per batch:", self.negative_per_batch)
        print("Total batches per epoch:", len(self))

    def _validate_dataset_indices(self):
        """Check that class indices are valid, disjoint and complete."""
        positive = set(self.dataset.positive_indices)
        negative = set(self.dataset.negative_indices)
        expected = set(range(len(self.dataset)))

        if positive & negative:
            raise ValueError(
                "Positive and Negative index lists overlap."
            )

        if positive | negative != expected:
            missing = expected - (positive | negative)
            extra = (positive | negative) - expected
            raise ValueError(
                "Class indices do not cover the dataset exactly. "
                f"Missing={len(missing)}, extra={len(extra)}."
            )

        for idx in positive:
            if int(self.dataset.slice_labels[idx]) != 1:
                raise ValueError(
                    f"Positive index {idx} has an inconsistent slice label."
                )

        for idx in negative:
            if int(self.dataset.slice_labels[idx]) != 0:
                raise ValueError(
                    f"Negative index {idx} has an inconsistent slice label."
                )

    def set_epoch(self, epoch):
        """Set epoch number so each epoch can have a different order."""
        self.epoch = int(epoch)

    def __len__(self):
        """Return the exact number of batches yielded by __iter__."""
        total_batches = 0

        for patient_idx in self.patient_indices:
            positive_count = len(
                self.patient_to_positive.get(patient_idx, [])
            )
            negative_count = len(
                self.patient_to_negative.get(patient_idx, [])
            )

            if positive_count > 0 and negative_count > 0:
                positive_batches = math.ceil(
                    positive_count / self.positive_per_batch
                )
                negative_batches = math.ceil(
                    negative_count / self.negative_per_batch
                )
                total_batches += max(
                    positive_batches,
                    negative_batches
                )
            else:
                available_count = positive_count + negative_count

                if self.drop_last:
                    total_batches += (
                        available_count // self.batch_size
                    )
                else:
                    total_batches += math.ceil(
                        available_count / self.batch_size
                    )

        return total_batches

    def _shuffle(self, indices, generator):
        """Return a shuffled copy when shuffle_slices=True."""
        indices = list(indices)

        if not self.shuffle_slices or len(indices) <= 1:
            return indices

        permutation = torch.randperm(
            len(indices),
            generator=generator
        ).tolist()

        return [indices[i] for i in permutation]

    def _draw_cyclic(
        self,
        pool,
        count,
        generator
    ):
        """
        Draw `count` indices from a persistent shuffled pool.

        The pool is reshuffled only after all its current elements
        have been consumed. This ensures complete class coverage
        before replacement sampling begins.
        """
        result = []

        while len(result) < count:
            if pool["position"] >= len(pool["indices"]):
                pool["indices"] = self._shuffle(
                    pool["source"],
                    generator
                )
                pool["position"] = 0

            remaining = count - len(result)
            available = (
                len(pool["indices"]) - pool["position"]
            )
            take = min(remaining, available)

            start = pool["position"]
            end = start + take

            result.extend(pool["indices"][start:end])
            pool["position"] = end

        return result

    def _make_pool(self, indices, generator):
        """Create a shuffled class pool for one patient and one epoch."""
        return {
            "source": list(indices),
            "indices": self._shuffle(indices, generator),
            "position": 0
        }

    def __iter__(self):
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)

        # Shuffle patient order deterministically for this epoch.
        if self.shuffle_patients and len(self.patient_indices) > 1:
            permutation = torch.randperm(
                len(self.patient_indices),
                generator=generator
            ).tolist()

            patients = [
                self.patient_indices[i]
                for i in permutation
            ]
        else:
            patients = list(self.patient_indices)

        for patient_idx in patients:
            positive_indices = self.patient_to_positive.get(
                patient_idx, []
            )
            negative_indices = self.patient_to_negative.get(
                patient_idx, []
            )

            # Case 1: Patient has both Positive and Negative slices.
            if positive_indices and negative_indices:
                num_batches = max(
                    math.ceil(
                        len(positive_indices)
                        / self.positive_per_batch
                    ),
                    math.ceil(
                        len(negative_indices)
                        / self.negative_per_batch
                    )
                )

                # One persistent pool per class for this patient.
                positive_pool = self._make_pool(
                    positive_indices, generator
                )
                negative_pool = self._make_pool(
                    negative_indices, generator
                )

                for _ in range(num_batches):
                    positive_batch = self._draw_cyclic(
                        positive_pool,
                        self.positive_per_batch,
                        generator
                    )
                    negative_batch = self._draw_cyclic(
                        negative_pool,
                        self.negative_per_batch,
                        generator
                    )

                    batch = positive_batch + negative_batch

                    # Shuffle positions within the batch.
                    if self.shuffle_slices and len(batch) > 1:
                        permutation = torch.randperm(
                            len(batch),
                            generator=generator
                        ).tolist()
                        batch = [batch[i] for i in permutation]

                    yield batch

            # Case 2: Patient has only one class.
            else:
                available_indices = (
                    positive_indices
                    if positive_indices
                    else negative_indices
                )

                ordered_indices = self._shuffle(
                    available_indices,
                    generator
                )

                for start in range(
                    0,
                    len(ordered_indices),
                    self.batch_size
                ):
                    batch = ordered_indices[
                        start:start + self.batch_size
                    ]

                    if (
                        self.drop_last
                        and len(batch) < self.batch_size
                    ):
                        continue

                    yield batch
