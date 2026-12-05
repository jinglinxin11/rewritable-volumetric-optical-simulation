# Selected three-bank readout scenario

The three-kernel CNN architecture and checkpoints are unchanged. This
scenario uses the same differential residual encoder on a separate random
matrix-vector multiplication (MVM) fixture.

| Parameter | Selected value |
| --- | ---: |
| Residual banks | 3, read independently |
| Binary depth planes per sign branch | 10 |
| Low-state relative transmission per plane | 0.9 |
| Nominal photoelectrons per bank before splitting | 1e8 |
| Branch copies per bank in this fixture | 16 |
| Integration-time multiplier | 1 |
| Shot noise | Gaussian approximation with Poisson counting variance |
| Electronic read noise | 3 electrons RMS per branch |
| Independent additive technical-noise fraction | 0 (not modeled) |

Run from the repository root:

```bash
python -m pip install -e .
python -B -m residual_material_cnn.benchmark_noisy_readout
```

The fixture uses 16 inputs, 8 outputs, 128 input vectors per seed, seeds
41/42/43, and five independent noise draws per seed. The two branch
variances are added at differential readout. The metric compares the
reconstructed output with XW^T / 16 and uses a fixed output span of 2:
`log2(2 / (sqrt(12) * RMSE))`.

| Condition | RMSE | Equivalent precision |
| --- | ---: | ---: |
| Encoding only | 1.50479e-6 | 18.55 bit |
| Shot and electronic read noise | 1.22151e-4 | 12.21 bit |

These are simulated random-MVM results, not measured hardware precision.
Zero independent additive technical noise is a modeling assumption.
The benchmark does not establish end-to-end MNIST accuracy under noise.
