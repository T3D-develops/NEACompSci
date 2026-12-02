"""Burn index calculation (Design 6.3 IndexCalculator, 7.5 NBR and dNBR).

NBR = (NIR - SWIR) / (NIR + SWIR), using nir (B8A or SR_B5) and swir2 (B12 or
SR_B7). dNBR = NBR before the fire - NBR after the fire. No data is NaN.
"""

from __future__ import annotations

import numpy as np

from stack import ProcessingError, SceneStack

# Band names used for NBR, looked up in each sensor's band_map (Design 8).
NIR_BAND = "nir"
SWIR_BAND = "swir2"


class IndexCalculator:
    """Computes NBR and dNBR rasters."""

    def nbr(self, nir: np.ndarray, swir: np.ndarray,
            valid_mask: np.ndarray | None = None) -> np.ndarray:
        """NBR as float32, NaN where NIR + SWIR = 0 or the pixel is not valid."""
        nir = np.asarray(nir, dtype=np.float32)
        swir = np.asarray(swir, dtype=np.float32)
        if nir.shape != swir.shape:
            raise ProcessingError("The NIR and SWIR bands are not on the same grid.")

        total = nir + swir
        with np.errstate(divide="ignore", invalid="ignore"):
            result = (nir - swir) / total
        result[total == 0] = np.nan

        if valid_mask is not None:
            valid_mask = np.asarray(valid_mask, dtype=bool)
            if valid_mask.shape != result.shape:
                raise ProcessingError("The valid-pixel mask does not match the bands.")
            result[~valid_mask] = np.nan
        return result.astype(np.float32)

    def stack_nbr(self, stack: SceneStack) -> np.ndarray:
        """NBR of a whole scene, with its mask carried through."""
        return self.nbr(stack.band(NIR_BAND), stack.band(SWIR_BAND), stack.valid_mask)

    def dnbr(self, pre: SceneStack, post: SceneStack) -> tuple[np.ndarray, np.ndarray]:
        """dNBR raster and its valid mask, from the baseline and post-fire stacks."""
        # Differencing is refused if the resampling orders differ (criterion 6).
        if pre.order != post.order:
            raise ProcessingError(
                "The before-fire and after-fire images were prepared at different map "
                f"detail ({pre.resolution:g} m and {post.resolution:g} m), so they "
                "cannot be compared."
            )
        if pre.valid_mask.shape != post.valid_mask.shape:
            raise ProcessingError(
                "The before-fire and after-fire images are not on the same grid."
            )

        difference = self.stack_nbr(pre) - self.stack_nbr(post)
        # NaN in either scene gives NaN, so the mask is carried through.
        valid = np.isfinite(difference)
        return difference.astype(np.float32), valid
