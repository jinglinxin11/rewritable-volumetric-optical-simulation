"""Reproduce the selected shot- and read-noise random-MVM benchmark."""

import json
import math

import numpy as np
import torch

from .config import MaterialConfig
from .encoding import encode_matrix

INPUTS = 16
OUTPUTS = 8
VECTORS = 128
SEEDS = (41, 42, 43)
DRAWS = 5
PHOTOELECTRONS_PER_BANK = 1e8
READ_NOISE_E_RMS = 3.0
SPAN = 2.0


def benchmark():
    """Measure equivalent bits of X @ W.T / INPUTS on the fixed random fixture."""
    material = MaterialConfig()
    copies = 2 * OUTPUTS
    per_branch = PHOTOELECTRONS_PER_BANK / copies
    clean_mse, noisy_mse = [], []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        weight = rng.uniform(-1, 1, (OUTPUTS, INPUTS))
        vectors = rng.random((VECTORS, INPUTS))
        target = torch.from_numpy(vectors @ weight.T / INPUTS)
        inputs = torch.from_numpy(vectors)
        encoded = encode_matrix(weight, material)
        transmissions = material.site_transmission ** encoded.counts.astype(np.float64)
        banks = []
        for scale, (plus, minus) in zip(encoded.scales, transmissions, strict=True):
            plus_mean = inputs @ torch.from_numpy(plus.T)
            minus_mean = inputs @ torch.from_numpy(minus.T)
            # The differential variance is the sum of the two independent branch variances.
            variance = per_branch * plus_mean + per_branch * minus_mean + 2 * READ_NOISE_E_RMS**2
            gain = float(scale / (INPUTS * material.contrast))
            banks.append((gain, plus_mean - minus_mean, variance.sqrt()))
        clean = sum(gain * signal for gain, signal, _ in banks)
        clean_mse.append((clean - target).square().mean().item())
        for draw in range(DRAWS):
            noise_rng = torch.Generator(device="cpu").manual_seed(50_000 + seed * DRAWS + draw)
            noisy = torch.zeros_like(target)
            for gain, signal, sigma in banks:
                noise = torch.randn(signal.shape, dtype=signal.dtype, generator=noise_rng)
                noisy += gain * (signal + sigma * noise / per_branch)
            noisy_mse.append((noisy - target).square().mean().item())

    def score(errors):
        rmse = math.sqrt(float(np.mean(errors)))
        return {"rmse": rmse, "equivalent_bits": math.log2(SPAN / (math.sqrt(12) * rmse))}

    return {
        "parameters": {
            "inputs": INPUTS,
            "outputs": OUTPUTS,
            "vectors_per_seed": VECTORS,
            "seeds": SEEDS,
            "noise_draws_per_seed": DRAWS,
            "residual_banks": material.residual_banks,
            "depth_per_branch": material.depth,
            "site_transmission": material.site_transmission,
            "branch_copies_per_bank": copies,
            "photoelectrons_per_bank_before_split": PHOTOELECTRONS_PER_BANK,
            "nominal_photoelectrons_per_branch": per_branch,
            "integration_multiplier": 1,
            "shot_noise": "Gaussian approximation to Poisson counting noise",
            "read_noise_e_rms_per_branch": READ_NOISE_E_RMS,
            "independent_additive_technical_noise_fraction": 0.0,
            "fixed_output_span": SPAN,
        },
        "clean": score(clean_mse),
        "shot_and_read_noise": score(noisy_mse),
    }


if __name__ == "__main__":
    print(json.dumps(benchmark(), indent=2, allow_nan=False))
