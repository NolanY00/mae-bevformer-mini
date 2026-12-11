import torch
import pytest
from src.models.mae import SmallMAE


def pytest_sessionstart(session):
    torch.set_num_threads(2)


@pytest.fixture
def model():
    torch.manual_seed(123)
    return SmallMAE(image_size=32, patch_size=8, encoder_embed_dim=48,
                    encoder_depth=2, encoder_num_heads=3, decoder_embed_dim=32,
                    decoder_depth=1, decoder_num_heads=4)
