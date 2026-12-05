import pytest

from residual_material_cnn.benchmark_noisy_readout import benchmark


def test_selected_noise_scenario_replays_reference():
    result = benchmark()
    assert result["parameters"]["nominal_photoelectrons_per_branch"] == 6.25e6
    assert result["parameters"]["independent_additive_technical_noise_fraction"] == 0
    assert result["clean"]["equivalent_bits"] == pytest.approx(18.54953, abs=0.005)
    assert result["shot_and_read_noise"]["equivalent_bits"] == pytest.approx(
        12.20656, abs=0.005
    )
