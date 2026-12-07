"""Compare the frozen CUDA FP64 radial outputs and distance adjoints to MACE."""
import argparse
from contextlib import nullcontext
from pathlib import Path

import torch

from mace_md_lab.exact_packed_radial import install_exact_packed_radials


def check(checkpoint):
    model = torch.load(checkpoint, weights_only=False, map_location="cuda")
    model = model.double().eval().requires_grad_(False)
    numbers = model.atomic_numbers
    types = [0, len(numbers) // 2, len(numbers) - 1]
    attrs = torch.eye(len(numbers), device="cuda", dtype=torch.float64)[types]
    edges = torch.randint(len(attrs), (2, 768), device="cuda")
    lengths = torch.linspace(0.04, float(model.r_max) + 0.5, 768,
                             device="cuda", dtype=torch.float64)[:, None].requires_grad_(True)
    results = []
    for packed in (False, True):
        with install_exact_packed_radials(model, tangent=True) if packed else nullcontext():
            raw, _ = model.radial_embedding(lengths, attrs, edges, numbers)
            values = [layer.conv_tp_weights(raw) for layer in model.interactions]
            values.extend(layer.density_fn(raw) for layer in model.interactions if hasattr(layer, "density_fn"))
            if not packed:
                adjoints = [torch.randn_like(value) for value in values]
            objective = sum((value * adjoint).sum() for value, adjoint in zip(values, adjoints))
            gradient, = torch.autograd.grad(objective, lengths)
            results.append([*(value.detach() for value in values), gradient])
    errors = [(left - right).abs().max().item() for left, right in zip(*results)]
    print(f"{checkpoint.name}  output errors {errors[:-1]}  distance adjoint error {errors[-1]:.3e}")
    for left, right in zip(*results):
        torch.testing.assert_close(left, right, atol=1e-8, rtol=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    args = parser.parse_args()
    torch.manual_seed(2904)
    for path in args.checkpoints:
        check(path)
