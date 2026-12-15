
import torch
from pathlib import Path

from models.ensemble_model import EnsembleFusionNet


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

NUM_CLASSES = 99

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "best_EnsembleFusionNet.pth"


def load_model():
    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    num_classes = NUM_CLASSES
    dropout = 0.35

    if isinstance(checkpoint, dict):
        model_config = checkpoint.get("model_config")
        if isinstance(model_config, dict):
            num_classes = int(model_config.get("num_classes", num_classes))
            dropout = float(model_config.get("dropout", dropout))

        if "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        elif "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint

    model = EnsembleFusionNet(
        num_classes=num_classes,
        pretrained=False,
        dropout=dropout
    )

    model.load_state_dict(state_dict, strict=True)

    model.to(DEVICE)
    model.eval()

    print("EnsembleFusionNet loaded successfully!")
    print("Device:", DEVICE)

    return model
