import json
from pathlib import Path
import torch

from backend.model import Generator, Discriminator

BASE = Path(__file__).resolve().parent.parent

def test_model_architecture_and_weights():
    with open(BASE / "models" / "config.json") as f:
        config = json.load(f)

    generator = Generator(
        config["input_dim"],
        config["hidden_dim"],
        config["latent_dim"]
    )

    discriminator = Discriminator(
        config["input_dim"],
        config["hidden_dim"]
    )

    generator.load_state_dict(torch.load(
        BASE / "models" / "generator.pth",
        map_location="cpu",
        weights_only=True
    ))

    discriminator.load_state_dict(torch.load(
        BASE / "models" / "discriminator.pth",
        map_location="cpu",
        weights_only=True
    ))

    generator.eval()
    discriminator.eval()

    x = torch.randn(2, 30, config["input_dim"])

    with torch.no_grad():
        reconstructed, latent = generator(x)
        decision = discriminator(reconstructed)

    assert reconstructed.shape == x.shape
    assert latent.shape == (2, config["latent_dim"])
    assert decision.shape == (2, 1)
    assert torch.isfinite(reconstructed).all()
