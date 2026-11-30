"""Scale-aware kernel / area helpers for the measurement code.

Every parameter that lives in *pixel* units must grow with the image
upscale factor (1.0 for RAW, 2 / 3 / 4 for SR). A kernel that stays
5 px after a 4x upscale is 4x too small in physical terms and biases
the measurement.

FASE 5 finding (30 Nov 2026): the un-scaled MORPH_CLOSE kernel
(5 px kept at 5 px after 4x upscale) shifted MIC diameters by
-0.12..-0.29 mm on IP17. Scaling the kernel 4x (blur 21, close 21,
min-area 480) removed the shift on every SR model and both cameras.
"""

from typing import Union


def scaled_kernel(base: int, factor: float) -> int:
    """Odd kernel size for ``base`` (the value at factor 1) scaled by ``factor``.

    Examples: base 5, factor 1 -> 5; factor 4 -> 21 (20 rounded up to odd).
    OpenCV blur / morphology kernels must be odd and >= 1.
    """
    k = int(round(int(base) * float(factor)))
    if k % 2 == 0:
        k += 1
    return max(1, k)


def scaled_min_area(base: Union[int, float], factor: float) -> float:
    """Area threshold for ``base`` (the value at factor 1) scaled by ``factor``.

    Areas grow with the square of the linear upscale factor, so the
    threshold is multiplied by ``factor**2``. Examples: base 30,
    factor 1 -> 30; factor 4 -> 480.
    """
    return float(base) * float(factor) ** 2
