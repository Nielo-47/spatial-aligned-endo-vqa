import io

import numpy as np
from PIL import Image
from torchvision import transforms

from config import INPUT_IMAGE_SIZE


class DataSerializer:
    _to_tensor = transforms.ToTensor()

    @staticmethod
    def serialize_array(arr):
        if arr is None:
            return None, None
        return arr.astype(np.float32).tobytes(), list(arr.shape)

    @staticmethod
    def deserialize_array(data, shape):
        if data is None or shape is None:
            return None
        return np.frombuffer(data, dtype=np.float32).reshape(shape)

    @staticmethod
    def pil_to_bytes(image, size=(INPUT_IMAGE_SIZE, INPUT_IMAGE_SIZE), fmt="JPEG", resample=Image.Resampling.LANCZOS):
        image.thumbnail(size, resample)
        buf = io.BytesIO()
        image.save(buf, format=fmt)
        return buf.getvalue()

    @classmethod
    def process_mask(cls, mask_path, size=INPUT_IMAGE_SIZE):
        mask = Image.open(mask_path).convert("L")
        mask.thumbnail((size, size), Image.Resampling.NEAREST)
        mask_tensor = cls._to_tensor(mask).squeeze(0)
        mask_bin = (mask_tensor > 0.5).float()
        mask_pil = transforms.ToPILImage()(mask_bin)
        return cls.pil_to_bytes(mask_pil, fmt="PNG", resample=Image.Resampling.NEAREST)
