"""Random rectangular cutouts that remove (mostly) occluded boxes."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from radaug import _random as rnd
from radaug._boxes import filter_targets, intersection_over_box
from radaug.base import Augmentation, Sample, check_probability, check_targets


@dataclass(frozen=True)
class CutoutConfig:
    """Configuration of :class:`Cutout`.

    Attributes:
        prob: Probability of applying the cutouts (one gate for all of them).
        params: Pairs ``(size_fraction, repeats)``: ``repeats`` cutouts whose edge length along
            each axis is drawn from ``[1, size_fraction * axis_size]``.
        iov_threshold: Boxes whose fraction covered by a cutout reaches this value are dropped.
    """

    prob: float = 0.1
    params: tuple[tuple[float, int], ...] = ((0.5, 1), (0.25, 2), (0.125, 4))
    iov_threshold: float = 0.6

    def __post_init__(self) -> None:
        check_probability("prob", self.prob)
        check_probability("iov_threshold", self.iov_threshold)
        for fraction, repeats in self.params:
            if not 0 < fraction <= 1 or repeats < 0:
                msg = f"invalid cutout params entry {(fraction, repeats)}"
                raise ValueError(msg)


class Cutout(Augmentation):
    """Overwrite random cuboids with a constant and drop boxes that are mostly covered.

    Each cutout is filled with one value drawn from ``U(image.min(), image.max())``, shared by
    all channels. Masks are not painted; only the instances of dropped boxes are removed.
    """

    def __init__(self, config: CutoutConfig | None = None) -> None:
        self.config = config or CutoutConfig()

    def apply(
        self,
        image: torch.Tensor,
        boxes: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        masks: torch.Tensor | None = None,
    ) -> Sample:
        """Apply the cutouts and update the targets; see :class:`Cutout`."""
        check_targets(image, boxes, labels, masks)
        cfg = self.config
        if not rnd.chance(cfg.prob):
            return Sample(image, boxes, labels, masks)

        out_image = image.clone()
        D, H, W = image.shape[1:]
        low, high = (float(v.item()) for v in torch.aminmax(image))
        alive = (
            torch.ones(boxes.shape[0], dtype=torch.bool, device=boxes.device)
            if boxes is not None
            else None
        )

        for fraction, repeats in cfg.params:
            for _ in range(repeats):
                size = [rnd.randint(1, max(1, int(n * fraction))) for n in (D, H, W)]
                start = [
                    max(0, rnd.randint(0, n) - s // 2) for n, s in zip((D, H, W), size, strict=True)
                ]
                stop = [min(n, a + s) for n, a, s in zip((D, H, W), start, size, strict=True)]
                out_image[:, start[0] : stop[0], start[1] : stop[1], start[2] : stop[2]] = (
                    rnd.uniform(low, high)
                )
                if boxes is not None and alive is not None:
                    region = torch.tensor(
                        [start[2], start[1], start[0], stop[2], stop[1], stop[0]],
                        dtype=boxes.dtype, device=boxes.device,
                    )  # fmt: skip
                    alive &= intersection_over_box(boxes, region) < cfg.iov_threshold

        if boxes is None or alive is None:
            return Sample(out_image, boxes, labels, masks)
        return filter_targets(alive, out_image, boxes, labels, masks)
