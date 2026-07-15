import cv2
import numpy as np
from PIL import Image


class GammaCLAHE(object):
    def __init__(self, gamma=1.0, clip_limit=2.0, tile_grid_size=(8, 8)):
        self.gamma = gamma
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size

    def __call__(self, img):
        """Convert a PIL image to a contrast-enhanced single-channel image.

        Both grayscale and RGB inputs are supported. The output is always a
        single-channel ``PIL.Image``.
        """
        img_np = np.array(img)

        if img_np.ndim == 2:
            gray_np = img_np.astype(np.uint8)

        elif img_np.ndim == 3:
            if img_np.shape[2] >= 3:
                gray_np = (
                    0.287 * img_np[:, :, 0] +
                    0.611 * img_np[:, :, 1] +
                    0.114 * img_np[:, :, 2]
                ).astype(np.uint8)
            else:
                gray_np = img_np[:, :, 0].astype(np.uint8)

        else:
            raise ValueError(f"Unsupported image shape: {img_np.shape}")

        # Gamma correction
        gamma_corrected = ((gray_np / 255.0) ** self.gamma) * 255.0
        gamma_corrected = np.clip(gamma_corrected, 0, 255).astype(np.uint8)

        # CLAHE
        clahe = cv2.createCLAHE(
            clipLimit=self.clip_limit,
            tileGridSize=self.tile_grid_size
        )
        clahe_img = clahe.apply(gamma_corrected)

        return Image.fromarray(clahe_img, mode="L")