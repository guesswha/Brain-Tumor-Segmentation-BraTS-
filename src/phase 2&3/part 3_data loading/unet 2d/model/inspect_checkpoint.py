import torch

CHECKPOINT_PATH = "check point/last_checkpoint.pth"

# Load checkpoint
checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location="cpu",
    weights_only=True
)

print("=" * 50)
print("CHECKPOINT INFORMATION")
print("=" * 50)

# Training information
print("Epoch:", checkpoint["epoch"])
print("Train Loss:", checkpoint["train_loss"])
print("Validation Loss:", checkpoint["validation_loss"])
print("Validation Dice:", checkpoint["validation_dice"])

# Model parameters
model_state = checkpoint["model_state_dict"]

print("\nMODEL PARAMETERS")
print("Number of layers:", len(model_state))

# Count model state elements
total_state_elements = sum(
    tensor.numel()
    for tensor in model_state.values()
)

# Exclude BatchNorm buffers
trainable_params = sum(
    tensor.numel()
    for name, tensor in model_state.items()
    if not name.endswith(
        (
            "running_mean",
            "running_var",
            "num_batches_tracked"
        )
    )
)

print(
    "Total state elements:",
    f"{total_state_elements:,}"
)

print(
    "Trainable parameters:",
    f"{trainable_params:,}"
)