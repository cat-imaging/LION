# =============================================================================
# This file is part of LION library
# License : GPL-3
#
# Author  : Ander Biguri
# =============================================================================
"""Tests for LION.metrics."""

import pytest
import torch
from skimage.metrics import peak_signal_noise_ratio as skim_psnr
from skimage.metrics import structural_similarity as skim_ssim

from LION.metrics.haarpsi import HAARPsi
from LION.metrics.psnr import PSNR
from LION.metrics.ssim import SSIM


@pytest.fixture
def pair():
    torch.manual_seed(0)
    target = torch.rand(3, 1, 32, 32)
    x = (target + 0.05 * torch.randn_like(target)).clamp(0, 1)
    return x, target


def _ref_psnr(x, t):
    x, t = x.squeeze().numpy(), t.squeeze().numpy()
    return skim_psnr(t, x, data_range=t.max() - t.min())


def _ref_ssim(x, t):
    x, t = x.squeeze().numpy(), t.squeeze().numpy()
    return skim_ssim(x, t, data_range=t.max() - t.min())


def test_batched_matches_whole_image_reference(pair):
    for batch_size in [1, 3]:
        for metric, ref in [(PSNR(), _ref_psnr), (SSIM(), _ref_ssim)]:
            x, target = pair[0][:batch_size], pair[1][:batch_size]
            vals = metric(x, target)
            assert vals.shape == (batch_size,)
            for i in range(batch_size):
                assert vals[i].item() == pytest.approx(ref(x[i], target[i]), rel=1e-5)

    for metric, ref in [(PSNR(), _ref_psnr), (SSIM(), _ref_ssim)]:
        x, target = pair[0][0], pair[1][0]
        assert metric(x, target, batched=False).item() == pytest.approx(
            ref(x, target), rel=1e-5
        )


@pytest.mark.parametrize("metric", [PSNR(), SSIM()])
def test_data_range(pair, metric):
    """data_range=None is the range of each target; a given one is used as is."""
    x, target = pair
    ranges = target.amax(dim=(1, 2, 3)) - target.amin(dim=(1, 2, 3))
    for i in range(len(x)):
        torch.testing.assert_close(
            metric(x[i : i + 1], target[i : i + 1], data_range=ranges[i].item()),
            metric(x[i : i + 1], target[i : i + 1]),
        )
    assert metric(x, target, data_range=2.0)[0] != metric(x, target)[0]


# --------------------------------------------------------------------------
# HAARPsi: same interface as PSNR and SSIM, values as piq's implementation


@pytest.fixture
def smooth_pair():
    torch.manual_seed(0)
    target = torch.nn.functional.avg_pool2d(torch.rand(3, 3, 64, 64), 2)
    x = (target + 0.05 * torch.randn_like(target)).clamp(0, 1)
    return x, target


@pytest.mark.parametrize("channels", [1, 3])
def test_haarpsi_matches_piq(smooth_pair, channels):
    piq = pytest.importorskip("piq")
    x, target = (v[:, :channels] for v in smooth_pair)
    torch.testing.assert_close(
        HAARPsi()(x, target, data_range=1.0),
        piq.haarpsi(x, target, data_range=1.0, reduction="none"),
        rtol=1e-3,
        atol=1e-4,
    )


# --------------------------------------------------------------------------
# CNR and WindowedError: known answers, same interface as PSNR and SSIM


def test_cnr_and_windowed_error_known_answers():
    from LION.metrics.cnr import CNR
    from LION.metrics.windowed_error import WindowedError
    from LION.operators.ct.ct_utils import from_density_to_HU, from_HU_to_density

    # CNR: region a is 10 everywhere, region b alternates 0 and 2 (mean 1, std 1)
    img = torch.zeros(2, 1, 4, 4)
    img[:, :, :2] = 10.0
    img[:, :, 2:, ::2] = 2.0
    a = torch.zeros(1, 4, 4, dtype=torch.bool)
    a[:, :2] = True
    cnr = CNR(a, ~a)
    assert cnr.higher_is_better
    vals = cnr(img)
    assert vals.shape == (2,)
    torch.testing.assert_close(vals, torch.full((2,), 9.0))
    assert cnr(img[0], batched=False).item() == pytest.approx(9.0)
    assert cnr(img, reduce="mean").item() == pytest.approx(9.0)

    # WindowedError on a target in HU: errors of 0, 10 and 100 HU, window (0, 50)
    target = torch.tensor([[[[0.0, 20.0, 40.0, 1000.0]]]])
    x = target + torch.tensor([0.0, 10.0, 10.0, 100.0])
    clip = WindowedError((0, 50), mode="clip", error="mae")(x, target)
    assert not WindowedError.higher_is_better
    # clipped: |0|, |30-20|, |50-40|, |50-50| -> mean 5
    assert clip.shape == (1,) and clip.item() == pytest.approx(5.0)
    mask = WindowedError((0, 50), mode="mask", error="rmse")(x, target)
    assert mask.item() == pytest.approx((200 / 3) ** 0.5)  # pixels 0..2 only

    # to_units: the same images in g/cm^3 give the same error
    dens = lambda hu: from_HU_to_density(hu)
    hu_err = WindowedError((0, 50), mode="mask", error="mae")(x, target)
    dens_err = WindowedError(
        (0, 50), to_units=from_density_to_HU, mode="mask", error="mae"
    )(dens(x), dens(target))
    assert dens_err.item() == pytest.approx(hu_err.item(), abs=1e-2)

    # the inverse of from_HU_to_density: exact above the clip at density 0
    hu = torch.tensor([-1000.0, -500.0, 0.0, 500.0, 1500.0])
    torch.testing.assert_close(
        from_density_to_HU(from_HU_to_density(hu)), hu, atol=1e-2, rtol=0
    )
    clipped = from_density_to_HU(from_HU_to_density(torch.tensor(-3000.0)))
    assert clipped.item() == pytest.approx(-1001.2, abs=0.05)
