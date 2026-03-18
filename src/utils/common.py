import random
import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def print_device_info(device: str, use_amp: bool | None = None) -> None:
    print("=" * 60)
    print(f"Используемое устройство: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        if use_amp is not None:
            print(f"AMP: {use_amp}")
    else:
        print("GPU недоступна, обучение будет на CPU")
    print("=" * 60)