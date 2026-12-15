# =============================================================================
# This file is part of LION library
# License : GPL-3
#
# Author  : Thanh Trung (Troy) Vu
# =============================================================================
"""PCM noise generation."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from statsmodels.tsa.arima_process import arma_generate_sample


def generate_dark_noise(
    num_measurements: int, dark_sigma: float | None, rng: np.random.Generator
) -> np.ndarray:
    r"""Generate dark noise.

    For measurement :math:`k`, the dark noise is

    .. math::

        e_k^{\mathrm{dark}} \sim \mathcal{N}(0, \sigma_{\mathrm{dark}}^2).

    If ``dark_sigma`` is ``None``, then :math:`e_k^{\mathrm{dark}} = 0`.

    - ``num_measurements``: Number of pattern measurements.
    - ``dark_sigma``: Absolute dark-noise standard deviation per pattern measurement, in
      photocurrent units.
    - ``rng``: NumPy random number generator.

    Return the absolute dark-noise array.
    """
    if dark_sigma is None:
        return np.zeros(num_measurements)
    return rng.standard_normal(num_measurements) * dark_sigma


def generate_bias_noise(
    num_measurements: int,
    *,
    i_bias: float,  # I_0
    bias_gradient_sigma: float | None,
    bias_sigma: float | None,
    rng: np.random.Generator,
) -> np.ndarray:
    r"""Generate bias noise.

    First, draw one random bias gradient

    .. math::

        g = \sigma_g \eta,  \qquad  \eta \sim \mathcal{N}(0, 1),

    where :math:`\sigma_g` is ``bias_gradient_sigma``, :math:`\mathcal{N}(0, 1)` is the standard normal distribution.

    For measurement :math:`k = 1, \ldots, M`, the bias component is

    .. math::

        e_k^{\mathrm{bias}} = I_{\mathrm{bias}}(1 + k g) + I_{\mathrm{bias}} \sigma_b \varepsilon_k,
        \qquad  \varepsilon_k \sim \mathcal{N}(0, 1),

    where :math:`I_{\mathrm{bias}}` is ``i_bias`` and :math:`\sigma_b` is ``bias_sigma``.
    Note that some formulations use :math:`I_{0}` instead of :math:`I_{\mathrm{bias}}`.

    Thus, the first term gives a linearly drifting bias shared across the
    measurement trace, while the second term gives independent random fluctuations around that drift.

    If either ``bias_gradient_sigma`` or ``bias_sigma`` is ``None``,
    the returned bias component is zero.

    - ``num_measurements``: Number of pattern measurements.
    - ``i_bias``: Constant bias photocurrent per pattern measurement.
    - ``bias_gradient_sigma``: Relative standard deviation of linear bias-current drift
      per measurement.
    - ``bias_sigma``: Relative standard deviation of independent bias-current
      fluctuations.
    - ``rng``: NumPy random number generator.

    Return the absolute bias-current trace, including the constant bias.
    """
    if bias_gradient_sigma is None or bias_sigma is None:
        return np.zeros(num_measurements)

    gradient = rng.standard_normal() * bias_gradient_sigma
    indices = np.arange(1, num_measurements + 1, dtype=np.float64)

    bias_noise = (
        i_bias * (1.0 + indices * gradient)
        + i_bias * rng.standard_normal(num_measurements) * bias_sigma
    )

    return bias_noise


def generate_beam_noise(
    num_measurements: int,
    *,
    beam_ar: Sequence[float] | None,
    beam_ma: Sequence[float] | None,
    beam_sigma: float | None,
    rng: np.random.Generator,
) -> np.ndarray:
    r"""Generate relative beam noise using an integrated ARMA model.

    Let :math:`a_1, \ldots, a_p` be the autoregressive coefficients in ``beam_ar`` and
    :math:`b_1, \ldots, b_q` the moving-average coefficients in ``beam_ma``. The ARMA process :math:`z_k` satisfies

    .. math::

        z_k = \sum_{i=1}^{p} a_i z_{k-i} + \varepsilon_k + \sum_{j=1}^{q} b_j \varepsilon_{k-j},

    with white-noise innovations

    .. math::

        \varepsilon_k \sim \mathcal{N}(0, \sigma_{\mathrm{beam}}^2),

    where :math:`\sigma_{\mathrm{beam}}` is ``beam_sigma``.

    The returned relative beam noise is the cumulative sum

    .. math::

        e_k^{\mathrm{rel}} = \sum_{\ell=1}^{k} z_\ell.

    Hence, the code first generates an ARMA trace and then integrates it using a cumulative sum.

    If any of ``beam_ar``, ``beam_ma``, or ``beam_sigma`` is ``None``, the returned relative beam noise is zero.

    - ``num_measurements``: Number of pattern measurements.
    - ``beam_ar``: Autoregressive coefficients of the beam-noise model.
    - ``beam_ma``: Moving-average coefficients of the beam-noise model.
    - ``beam_sigma``: Relative ARMA innovation standard deviation.
    - ``rng``: NumPy random number generator.

    Return the relative beam-noise array.
    """
    if beam_ar is None or beam_ma is None or beam_sigma is None:
        return np.zeros(num_measurements)

    ar_poly = np.r_[1.0, -np.asarray(beam_ar, dtype=np.float64)]
    ma_poly = np.r_[1.0, np.asarray(beam_ma, dtype=np.float64)]

    arma_part = arma_generate_sample(
        ar=ar_poly,
        ma=ma_poly,
        nsample=num_measurements,
        scale=beam_sigma,  # type: ignore
        distrvs=rng.standard_normal,
    )
    rel_beam_noise = np.cumsum(arma_part)

    return rel_beam_noise


def generate_pairwise_swap_indices(
    num_pairs: int, rng: np.random.Generator, device: torch.device
) -> torch.Tensor:
    """Generate a random pairwise permutation of interleaved indices.

    For each pair

    .. math::

        (2k, 2k + 1),

    independently return either

    .. math::

        (2k, 2k + 1)

    or

    .. math::

        (2k + 1, 2k).

    - ``num_pairs``: Number of index pairs.
    - ``rng``: NumPy random number generator.
    - ``device``: Device of the returned tensor.

    Return the pairwise-permuted indices of length ``2 * num_pairs``.
    """
    i_swap = torch.arange(2 * num_pairs, dtype=torch.long, device=device)
    do_swap = torch.as_tensor(
        rng.integers(0, 2, size=num_pairs), dtype=torch.long, device=device
    )
    # Pairs corresponding to 0s remain unchanged,
    # pairs corresponding to 1s are swapped.
    i_swap[0::2] += do_swap
    i_swap[1::2] -= do_swap
    return i_swap


def photocurrent_add_split_measurement_noise(
    *,
    y_clean_plus: torch.Tensor,
    y_clean_minus: torch.Tensor,
    e_abs_trace: torch.Tensor,
    e_rel: torch.Tensor,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""Add synthetic noise to split-Hadamard measurements.

    Let the clean positive and negative measurements be

    .. math::

        y_k^+,  \qquad  y_k^-,  \qquad  k = 1, \ldots, n.

    They are interleaved into a single trace

    .. math::

        \mathbf{s} = (y_1^+, y_1^-, y_2^+, y_2^-, \ldots, y_n^+, y_n^-)^\top.

    Within each positive-negative pair, a random permutation :math:`\pi` either keeps or swaps the two noise samples.
    Thus, for each pair,

    .. math::

        \bigl(\pi(2k-1), \pi(2k)\bigr) \in \{(2k-1, 2k), (2k, 2k-1)\}.

    The noise added to trace sample :math:`j` is

    .. math::

        n_j = e^{\mathrm{abs}}_{\pi(j)} + s_j e^{\mathrm{rel}}_{\pi(j)}.

    Therefore the noisy trace is

    .. math::

        \widetilde{s}_j = s_j + n_j = s_j\left(1 + e^{\mathrm{rel}}_{\pi(j)}\right) + e^{\mathrm{abs}}_{\pi(j)}.

    Finally, the interleaved trace is split back into positive and negative
    measurements,

    .. math::

        \widetilde{y}_k^+ = \widetilde{s}_{2k-1},  \qquad  \widetilde{y}_k^- = \widetilde{s}_{2k}.

    - ``y_clean_plus``: Positive-pattern noiseless measurements.
    - ``y_clean_minus``: Negative-pattern noiseless measurements.
    - ``e_abs_trace``: Absolute noise component.
    - ``e_rel``: Relative noise component.
    - ``rng``: NumPy random number generator.

    Return the noisy positive and negative measurements, the interleaved noisy trace
    in positive-negative order, and the flat permutation indices ``i_swap`` mapping
    that order to acquisition order. The indices use the noise trace device.
    """
    n = int(y_clean_plus.numel())
    device = e_abs_trace.device

    i_swap = generate_pairwise_swap_indices(num_pairs=n, rng=rng, device=device)

    interleaved_signal = torch.stack([y_clean_plus, y_clean_minus], dim=1).reshape(-1)

    i_noise = e_abs_trace[i_swap] + interleaved_signal * e_rel[i_swap]
    noisy_interleaved_trace = interleaved_signal + i_noise

    i_noise_matrix = i_noise.reshape(n, 2)

    y_plus_noise = y_clean_plus + i_noise_matrix[:, 0]
    y_minus_noise = y_clean_minus + i_noise_matrix[:, 1]

    return y_plus_noise, y_minus_noise, noisy_interleaved_trace, i_swap


def photocurrent_add_noise(
    measurements: torch.Tensor,
    total_photocurrent: float | torch.Tensor,
    *,
    dark_sigma: float,
    beam_ar: Sequence[float] = (-0.9221, -0.1709, -0.0769, -0.0354),
    beam_ma: Sequence[float] = (0.0377, -0.3669),
    beam_sigma: float = 1.2e-4,
    bias_sigma: float = 2.9e-5,
    bias_gradient_sigma: float = 1.6e-7,
    signal_to_bias_ratio: float = 0.3,
    rng: np.random.Generator | None = None,
    enable_gradients: bool = False,
) -> torch.Tensor:
    r"""Simulate noisy differential PCM measurements from split Hadamard measurements.

    A signed Hadamard measurement :math:`y_k` is the difference between two
    positive and negative pattern measurements. Their clean photocurrents are

    .. math::

        s_k^+ = \frac{S + y_k}{2}, \qquad
        s_k^- = \frac{S - y_k}{2},

    where :math:`S` is the all-on photocurrent.

    Each pattern measurement receives multiplicative beam fluctuations
    (integrated ARMA), additive bias current with drift and random
    fluctuations, and additive Gaussian dark noise. The positive and
    negative patterns are measured in random order within each pair.
    The constant bias is present in both measurements and cancels when
    their noisy photocurrents are subtracted.

    Beam and bias parameters default to a reference PCM acquisition setup.
    Supply ``dark_sigma`` in the same units as ``measurements``. If
    ``rng`` is ``None``, its seed is drawn from PyTorch's CPU random
    generator.
    To disable an individual fluctuation source, set its standard
    deviation to zero. The constant bias current is still present.
    Noise should be simulated separately for each repeated acquisition,
    before averaging its measurements.

    - ``measurements``: One-dimensional clean signed Hadamard measurements,
      in pattern-pair order.
    - ``total_photocurrent``: All-on photocurrent :math:`S`, in the same units
      as ``measurements`` (the image sum for LION's unnormalised PCM
      operator).
    - ``dark_sigma``: Absolute dark-noise standard deviation per pattern measurement, in
      photocurrent units.
    - ``beam_ar``: Autoregressive coefficients of the beam-noise model.
    - ``beam_ma``: Moving-average coefficients of the beam-noise model.
    - ``beam_sigma``: Relative ARMA innovation standard deviation.
    - ``bias_sigma``: Relative standard deviation of independent bias-current
      fluctuations.
    - ``bias_gradient_sigma``: Relative standard deviation of linear bias-current drift
      per measurement.
    - ``signal_to_bias_ratio``: All-on photocurrent divided by the constant
      bias current.
    - ``rng``: NumPy random number generator.
    - ``enable_gradients``: If ``True``, retain gradients through the clean
      measurements; otherwise detach them and disable autograd.
      ``total_photocurrent`` is treated as a fixed scalar.

    Return the noisy differential Hadamard measurements with the same shape, dtype,
    device and pattern-pair order as ``measurements``. The input tensor is not
    modified.
    """
    if measurements.ndim != 1:
        raise ValueError("measurements must be a one-dimensional tensor")
    if not np.isfinite(signal_to_bias_ratio) or signal_to_bias_ratio <= 0:
        raise ValueError("signal_to_bias_ratio must be a finite positive number")

    kwargs = dict(
        dark_sigma=dark_sigma,
        beam_ar=beam_ar,
        beam_ma=beam_ma,
        beam_sigma=beam_sigma,
        bias_sigma=bias_sigma,
        bias_gradient_sigma=bias_gradient_sigma,
        signal_to_bias_ratio=signal_to_bias_ratio,
        rng=rng,
    )
    if enable_gradients:
        return _photocurrent_add_noise(measurements, total_photocurrent, **kwargs)
    if torch.is_tensor(measurements):
        measurements = measurements.detach()
    with torch.no_grad():
        return _photocurrent_add_noise(measurements, total_photocurrent, **kwargs)


def _photocurrent_add_noise(
    measurements: torch.Tensor,
    total_photocurrent: float | torch.Tensor,
    *,
    dark_sigma: float,
    beam_ar: Sequence[float],
    beam_ma: Sequence[float],
    beam_sigma: float,
    bias_sigma: float,
    bias_gradient_sigma: float,
    signal_to_bias_ratio: float,
    rng: np.random.Generator | None,
) -> torch.Tensor:
    total = float(total_photocurrent)

    if rng is None:
        rng = np.random.default_rng(torch.randint(2**32, (), device="cpu").item())
    n = measurements.numel()
    num_exposures = 2 * n
    beam = generate_beam_noise(
        num_exposures,
        beam_ar=beam_ar,
        beam_ma=beam_ma,
        beam_sigma=beam_sigma,
        rng=rng,
    )
    bias = generate_bias_noise(
        num_exposures,
        i_bias=total / signal_to_bias_ratio,
        bias_gradient_sigma=bias_gradient_sigma,
        bias_sigma=bias_sigma,
        rng=rng,
    )
    dark = generate_dark_noise(num_exposures, dark_sigma=dark_sigma, rng=rng)
    absolute = torch.as_tensor(
        dark + bias, dtype=measurements.dtype, device=measurements.device
    )
    relative = torch.as_tensor(
        beam, dtype=measurements.dtype, device=measurements.device
    )
    plus, minus, _, _ = photocurrent_add_split_measurement_noise(
        y_clean_plus=(total + measurements) / 2,
        y_clean_minus=(total - measurements) / 2,
        e_abs_trace=absolute,
        e_rel=relative,
        rng=rng,
    )
    return plus - minus
