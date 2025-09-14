import torch


def set_torch_default_device(force_cpu: bool = False):
    device = torch.device("cpu")

    if not force_cpu:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available and torch.backends.mps.is_built():
            device = torch.device("mps")

    torch.set_default_device(device)
