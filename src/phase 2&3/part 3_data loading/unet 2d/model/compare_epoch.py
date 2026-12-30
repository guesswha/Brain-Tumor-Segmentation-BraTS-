import torch

best = torch.load(
    "check point/best_model.pth",
    map_location="cpu",
    weights_only=True
)

last = torch.load(
    "check point/last_checkpoint.pth",
    map_location="cpu",
    weights_only=True
)

print("Best epoch:", best["epoch"])
print("Last epoch:", last["epoch"])

same = all(
    torch.equal(
        best["model_state_dict"][key],
        last["model_state_dict"][key]
    )
    for key in best["model_state_dict"]
)

print("Same model weights:", same)