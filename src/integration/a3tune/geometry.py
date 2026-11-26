import numpy as np

def _letterbox(image, mask, background):
    """Pad image+mask jointly to a square canvas, preserving aspect ratio.

    Returns (square_image, square_mask, geom) where geom records the original
    size and the padding offsets in the square canvas, so a predicted heatmap can
    be mapped back to original-image coordinates before scoring.
    """
    from PIL import Image

    width, height = image.size
    size = max(width, height)
    pad_x = (size - width) // 2
    pad_y = (size - height) // 2

    square_image = Image.new("RGB", (size, size), background)
    square_image.paste(image, (pad_x, pad_y))
    square_mask = Image.new("L", (size, size), 0)
    square_mask.paste(mask, (pad_x, pad_y))

    geom = {
        "orig_w": width,
        "orig_h": height,
        "pad_x": pad_x,
        "pad_y": pad_y,
        "pad_size": size,
    }
    return square_image, square_mask, geom

def _image_background(image_processor) -> tuple:
    mean = image_processor.image_mean
    return tuple(int(x * 255) for x in mean)

def _unpad_heatmap(heatmap, geom):
    """Map a square-canvas heatmap back to original-image coordinates.

    Upsamples the coarse grid to the square canvas, crops the padding using the
    recorded offsets (at canvas resolution, not on the coarse grid), then resizes
    to the original image size.
    """
    import cv2

    size = geom["pad_size"]
    canvas = cv2.resize(heatmap, (size, size), interpolation=cv2.INTER_CUBIC)
    x0, y0 = geom["pad_x"], geom["pad_y"]
    cropped = canvas[y0:y0 + geom["orig_h"], x0:x0 + geom["orig_w"]]
    return cv2.resize(
        cropped, (geom["orig_w"], geom["orig_h"]), interpolation=cv2.INTER_CUBIC
    ).astype(np.float32)

__all__ = [
    "_letterbox",
    "_image_background",
    "_unpad_heatmap",
]
