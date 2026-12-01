# builtin

# external
import torch

# internal


def initialize_model(model, path, *, device):
    saved = torch.load(path, map_location=device, weights_only=True)
    if saved["model_spec"] != model.spec:
        raise ValueError("initial_model does not match the configured model")
    model.load_state_dict(saved["model"], strict=True)
