# =============================================================================
# This file is part of LION library
# License : GPL-3
#
# Author  : Thanh Trung (Troy) Vu
# =============================================================================
"""Realistic differential PCM acquisition noise."""

import numpy as np
import pytest
import torch

from LION.operators.pcm import PhotocurrentMapOp, Subsampler
from LION.operators.pcm.pcm_noise import (
    generate_bias_noise,
    generate_beam_noise,
    generate_dark_noise,
    generate_pairwise_swap_indices,
    photocurrent_add_split_measurement_noise,
    photocurrent_add_noise,
)
from LION.utils.rng import seeded


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)]
)
def test_pcm_acquisition_noise(device):
    """Compare a complete acquisition with the noise equations for each pattern measurement."""
    x = torch.arange(1, 17, dtype=torch.float64, device=device).reshape(4, 4)
    op = PhotocurrentMapOp(
        J=2,
        subsampler=Subsampler(n=16, delta=0.5, coarseJ=1, rng=np.random.default_rng(0)),
        device=device,
    )
    y = op(x)
    total = x.sum().item()
    y_original = y.clone()
    seed = 42
    dark_sigma = 0.03
    ar = (-0.9221, -0.1709, -0.0769, -0.0354)
    ma = (0.0377, -0.3669)
    noisy = photocurrent_add_noise(
        y, total, dark_sigma=dark_sigma, rng=np.random.default_rng(seed)
    )

    # Independent scalar ARMA recurrence, then noise on individual pattern measurements.
    rng = np.random.default_rng(seed)
    m = 2 * y.numel()
    innovations = 1.2e-4 * rng.standard_normal(m)
    arma = np.zeros(m)
    for k in range(m):
        arma[k] = innovations[k]
        for i, a in enumerate(ar, 1):
            if k >= i:
                arma[k] += a * arma[k - i]
        for j, b in enumerate(ma, 1):
            if k >= j:
                arma[k] += b * innovations[k - j]
    beam = np.cumsum(arma)
    bias = total / 0.3
    gradient = 1.6e-7 * rng.standard_normal()
    bias_trace = bias * (1 + np.arange(1, m + 1) * gradient)
    bias_trace += bias * 2.9e-5 * rng.standard_normal(m)
    dark = dark_sigma * rng.standard_normal(m)
    swaps = rng.integers(0, 2, size=y.numel())
    clean = y.detach().cpu().numpy()
    expected = np.empty_like(clean)
    for k, value in enumerate(clean):
        p, q = 2 * k + swaps[k], 2 * k + 1 - swaps[k]
        plus = (total + value) / 2 * (1 + beam[p]) + bias_trace[p] + dark[p]
        minus = (total - value) / 2 * (1 + beam[q]) + bias_trace[q] + dark[q]
        expected[k] = plus - minus
    torch.testing.assert_close(noisy, y.new_tensor(expected), rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(y, y_original, rtol=0, atol=0)
    assert not torch.equal(noisy, y)
    assert noisy.device == y.device and noisy.dtype == y.dtype

    with pytest.raises(ValueError, match="one-dimensional"):
        photocurrent_add_noise(y.reshape(2, -1), total, dark_sigma=dark_sigma)
    for invalid_ratio in (0, -0.3, float("nan")):
        with pytest.raises(ValueError, match="finite positive"):
            photocurrent_add_noise(
                y, total, dark_sigma=dark_sigma, signal_to_bias_ratio=invalid_ratio
            )

    # Noise-free case, same measurement units, and per-sample reproducibility.
    torch.testing.assert_close(
        photocurrent_add_noise(
            y, total, dark_sigma=0, beam_sigma=0, bias_sigma=0, bias_gradient_sigma=0
        ),
        y,
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        photocurrent_add_noise(
            2 * y,
            2 * total,
            dark_sigma=2 * dark_sigma,
            rng=np.random.default_rng(seed),
        ),
        2 * noisy,
    )
    state = torch.get_rng_state()
    with seeded(0, "pcm", 1, device=y.device):
        first = photocurrent_add_noise(y, total, dark_sigma=dark_sigma)
    with seeded(0, "pcm", 1, device=y.device):
        second = photocurrent_add_noise(y, total, dark_sigma=dark_sigma)
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    assert torch.equal(torch.get_rng_state(), state)


def test_pcm_noise_components():
    """Compare each generator with an independent scalar noise calculation."""
    m = 128
    sigma = 0.02
    i_bias = 2.5
    seed = 42
    ar = (0.4, -0.2)
    ma = (0.1,)
    rng = np.random.default_rng(seed)
    reference = np.random.default_rng(seed)

    beam = generate_beam_noise(m, beam_ar=ar, beam_ma=ma, beam_sigma=sigma, rng=rng)
    innovations = sigma * reference.standard_normal(m)
    arma = np.zeros(m)
    for k in range(m):
        arma[k] = innovations[k]
        for i, a in enumerate(ar, 1):
            if k >= i:
                arma[k] += a * arma[k - i]
        for j, b in enumerate(ma, 1):
            if k >= j:
                arma[k] += b * innovations[k - j]
    np.testing.assert_allclose(beam, np.cumsum(arma), atol=1e-14, rtol=1e-14)

    bias = generate_bias_noise(
        m, i_bias=i_bias, bias_gradient_sigma=sigma, bias_sigma=sigma, rng=rng
    )
    gradient = sigma * reference.standard_normal()
    expected_bias = (
        i_bias * (1 + np.arange(1, m + 1) * gradient)
        + i_bias * reference.standard_normal(m) * sigma
    )
    np.testing.assert_array_equal(bias, expected_bias)

    dark = generate_dark_noise(m, dark_sigma=sigma, rng=rng)
    np.testing.assert_array_equal(dark, sigma * reference.standard_normal(m))
    assert rng.bit_generator.state == reference.bit_generator.state

    np.testing.assert_array_equal(
        generate_beam_noise(m, beam_ar=ar, beam_ma=ma, beam_sigma=0, rng=rng),
        np.zeros(m),
    )
    np.testing.assert_array_equal(
        generate_bias_noise(
            m, i_bias=i_bias, bias_gradient_sigma=0, bias_sigma=0, rng=rng
        ),
        np.full(m, i_bias),
    )
    np.testing.assert_array_equal(
        generate_dark_noise(m, dark_sigma=0, rng=rng), np.zeros(m)
    )


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)]
)
def test_pairwise_swap_indices(device):
    """Check pair membership, output device and random draw reproducibility."""
    n = 128
    rng = np.random.default_rng(42)
    reference = np.random.default_rng(42)
    indices = generate_pairwise_swap_indices(n, rng=rng, device=torch.device(device))
    swaps = reference.integers(0, 2, size=n)
    np.testing.assert_array_equal(indices[::2].cpu().numpy(), 2 * np.arange(n) + swaps)
    np.testing.assert_array_equal(
        indices[1::2].cpu().numpy(), 2 * np.arange(n) + 1 - swaps
    )
    assert indices.dtype == torch.long
    assert indices.device.type == device
    assert rng.bit_generator.state == reference.bit_generator.state


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)]
)
def test_pcm_exposure_noise(device):
    """Check noisy positive and negative pattern measurements and their order."""
    plus_clean = torch.tensor([2.0, 4.0, 8.0], dtype=torch.float64, device=device)
    minus_clean = torch.tensor([1.0, 3.0, 6.0], dtype=torch.float64, device=device)
    absolute = torch.arange(6, dtype=torch.float64, device=device) / 10
    relative = torch.arange(6, dtype=torch.float64, device=device) / 100
    rng = np.random.default_rng(42)
    reference = np.random.default_rng(42)

    plus, minus, interleaved, i_swap = photocurrent_add_split_measurement_noise(
        y_clean_plus=plus_clean,
        y_clean_minus=minus_clean,
        e_abs_trace=absolute,
        e_rel=relative,
        rng=rng,
    )
    swaps = reference.integers(0, 2, size=3)
    expected_idx = np.column_stack(
        (2 * np.arange(3) + swaps, 2 * np.arange(3) + 1 - swaps)
    ).ravel()
    np.testing.assert_array_equal(i_swap.cpu().numpy(), expected_idx)
    clean = torch.stack((plus_clean, minus_clean), dim=1).flatten()
    expected_trace = clean + (absolute[i_swap] + clean * relative[i_swap])
    torch.testing.assert_close(interleaved, expected_trace, rtol=0, atol=0)
    torch.testing.assert_close(plus, expected_trace[::2], rtol=0, atol=0)
    torch.testing.assert_close(minus, expected_trace[1::2], rtol=0, atol=0)
    assert interleaved[i_swap].shape == (6,)
    assert rng.bit_generator.state == reference.bit_generator.state


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)]
)
def test_pcm_noise_gradients(device):
    """Match forward values with and without gradients, and test backprop."""
    y = torch.linspace(-1, 1, 32, device=device, requires_grad=True)
    no_grad = photocurrent_add_noise(
        y, 2.0, dark_sigma=0.001, rng=np.random.default_rng(12)
    )
    with_grad = photocurrent_add_noise(
        y,
        2.0,
        dark_sigma=0.001,
        rng=np.random.default_rng(12),
        enable_gradients=True,
    )
    torch.testing.assert_close(no_grad, with_grad, rtol=0, atol=0)
    assert not no_grad.requires_grad
    assert with_grad.requires_grad
    with_grad.sum().backward()
    assert y.grad is not None
    assert torch.isfinite(y.grad).all()
