
import torch
import torch.nn as nn


class DiceBCELoss(nn.Module):

    def __init__(
        self,
        bce_weight=0.5,
        dice_weight=0.5,
        smooth=1e-6
    ):
        super().__init__()

        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth

        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, targets):

        # BCE loss
        bce_loss = self.bce(
            logits,
            targets
        )

        # Convert logits to probabilities
        probabilities = torch.sigmoid(logits)

        # Flatten spatial dimensions per sample
        probabilities = probabilities.flatten(start_dim=1)
        targets = targets.flatten(start_dim=1)

        # Calculate Dice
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
        total_loss = (
            self.bce_weight * bce_loss
            + self.dice_weight * dice_loss
        )

        return total_loss
