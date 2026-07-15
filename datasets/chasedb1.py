from .base_dataset import BaseRetinalDataset


class CHASEDB1Dataset(BaseRetinalDataset):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, image_folder="images", mask_folder="labels", image_mode="L", **kwargs)
