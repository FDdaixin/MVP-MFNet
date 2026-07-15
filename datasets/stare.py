from .base_dataset import BaseRetinalDataset


class STAREDataset(BaseRetinalDataset):
    """Dataset adapter for the standard STARE naming convention.

    Images are typically named ``im0001.ppm`` and annotations are named
    ``im0001.ah.ppm`` or ``im0001.vk.ppm``. Pairing uses the identifier before
    the first period, for example ``im0001``.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(
            *args,
            image_folder="images",
            mask_folder="labels",
            image_mode="L",
            **kwargs
        )

    def _image_key(self, filename: str) -> str:
        return filename.split(".")[0]

    def _mask_key(self, filename: str) -> str:
        return filename.split(".")[0]