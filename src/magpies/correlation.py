"""Normalised cross-correlation that only counts valid voxels of both volumes."""

import torch
from scipy.fft import next_fast_len


class MaskedCorrelator:
    """Slide templates over images and score every position from -1 to 1.

    At each position, mean and contrast are taken from the overlap of the two masks
    only (Padfield 2012), so masked areas and brightness changes have no influence.
    Works in 2D and 3D. image may have one more axis in front than mask, for several
    images that share a mask; their Fourier transforms are then computed only once.
    """

    def __init__(
        self,
        image: torch.Tensor,
        mask: torch.Tensor,
        template_shape: tuple[int, ...],
    ):
        self.shape = mask.shape
        self.several = image.ndim > mask.ndim
        self.template_shape = tuple(template_shape)
        self.axes = tuple(range(-mask.ndim, 0))
        self.size = [
            next_fast_len(a + b - 1, real=True)
            for a, b in zip(self.shape, self.template_shape, strict=True)
        ]
        mask = mask.to(image.dtype)
        valid = image[..., mask > 0]
        image = (image - valid.mean()) / valid.std() * mask
        self.image_ft = self._fft(image)
        self.square_ft = self._fft(image**2)
        self.mask_ft = self._fft(mask)

    def _fft(self, x: torch.Tensor) -> torch.Tensor:
        return torch.fft.rfftn(x, s=self.size, dim=self.axes)

    def _correlate(self, a_ft: torch.Tensor, b_ft: torch.Tensor) -> torch.Tensor:
        full = torch.fft.irfftn(a_ft * b_ft.conj(), s=self.size, dim=self.axes)
        # Move the score to the template centre instead of its first voxel.
        centred = full.roll([n // 2 for n in self.template_shape], self.axes)
        return centred[(..., *(slice(0, n) for n in self.shape))]

    def __call__(
        self, templates: torch.Tensor, masks: torch.Tensor, min_overlap: float = 0.5
    ) -> torch.Tensor:
        """Score a batch of templates; output is [batch, *image.shape].

        Positions where less than min_overlap of the template mask meets valid
        image are set to -1.
        """
        masks = masks.to(templates.dtype)
        if self.several:
            templates, masks = templates[:, None], masks[:, None]
        count = masks.sum(self.axes, keepdim=True)
        mean = (templates * masks).sum(self.axes, keepdim=True) / count
        centred = (templates - mean) * masks
        centred = centred / ((centred**2).sum(self.axes, keepdim=True) / count).sqrt()

        template_ft, mask_ft = self._fft(centred), self._fft(masks)
        overlap = self._correlate(self.mask_ft, mask_ft)
        enough = overlap >= min_overlap * count
        overlap = overlap.clamp(min=1)
        image_sum = self._correlate(self.image_ft, mask_ft)
        template_sum = self._correlate(self.mask_ft, template_ft)
        covariance = (
            self._correlate(self.image_ft, template_ft)
            - image_sum * template_sum / overlap
        )
        image_var = self._correlate(self.square_ft, mask_ft) - image_sum**2 / overlap
        square_ft = self._fft(centred**2)
        template_var = (
            self._correlate(self.mask_ft, square_ft) - template_sum**2 / overlap
        )
        floor = 1e-3 * overlap  # variance this low means an empty area
        usable = enough & (image_var > floor) & (template_var > floor)
        scale = (image_var.clamp(min=1e-6) * template_var.clamp(min=1e-6)).sqrt()
        return torch.where(usable, covariance / scale, -1.0)
