import pytest
import torch

from magpies.correlation import MaskedCorrelator


def noise(*shape, seed=0):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def peak(scores):
    return tuple(int(i) for i in torch.unravel_index(scores.argmax(), scores.shape))


@pytest.mark.parametrize(
    "shape, size, centre",
    [((90, 80), (21, 21), (30, 55)), ((24, 40, 44), (9, 15, 15), (11, 25, 14))],
)
def test_peak_is_at_the_template_centre_with_score_one(shape, size, centre):
    image = noise(*shape)
    start = [c - n // 2 for c, n in zip(centre, size, strict=True)]
    window = tuple(slice(s, s + n) for s, n in zip(start, size, strict=True))
    template = 3 * image[window] + 7  # brightness and contrast must not matter
    correlator = MaskedCorrelator(image, torch.ones(shape), size)
    scores = correlator(template[None], torch.ones(1, *size))[0]
    assert scores.shape == shape
    assert peak(scores) == centre
    assert scores.max() == pytest.approx(1.0, abs=1e-3)


def test_masked_template_area_has_no_influence():
    image = noise(90, 80)
    template = image[20:41, 45:66].clone()
    mask = torch.ones(21, 21)
    template[:8], mask[:8] = 100.0, 0.0
    scores = MaskedCorrelator(image, torch.ones(90, 80), (21, 21))(
        template[None], mask[None]
    )[0]
    assert peak(scores) == (30, 55)
    assert scores.max() == pytest.approx(1.0, abs=1e-3)


def test_masked_image_area_has_no_influence():
    image = noise(90, 80)
    template = image[20:41, 45:66].clone()
    mask = torch.ones(90, 80)
    image[20:28], mask[20:28] = 100.0, 0.0
    scores = MaskedCorrelator(image, mask, (21, 21))(
        template[None], torch.ones(1, 21, 21)
    )[0]
    assert peak(scores) == (30, 55)
    assert scores.max() == pytest.approx(1.0, abs=1e-3)


def test_positions_with_too_little_overlap_are_not_scored():
    scores = MaskedCorrelator(noise(60, 60), torch.ones(60, 60), (21, 21))(
        noise(1, 21, 21, seed=1), torch.ones(1, 21, 21), min_overlap=0.7
    )[0]
    assert scores[0, 0] == -1
    assert scores[30, 30] > -1


def test_several_images_give_the_same_scores_as_one_at_a_time():
    images, mask = noise(3, 60, 50), torch.ones(60, 50)
    templates, masks = noise(2, 15, 15, seed=1), torch.ones(2, 15, 15)
    together = MaskedCorrelator(images, mask, (15, 15))(templates, masks)
    assert together.shape == (2, 3, 60, 50)
    for level in range(3):
        alone = MaskedCorrelator(images[level], mask, (15, 15))(templates, masks)
        torch.testing.assert_close(together[:, level], alone, atol=1e-4, rtol=0)
