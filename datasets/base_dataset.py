import random
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode

from utils.tile_utils import tile_image


IMG_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".ppm", ".gif"}


class BaseRetinalDataset(Dataset):
    def __init__(
        self,
        root_dir,
        split: str = "train",
        image_transform=None,
        mask_transform=None,
        augment: bool = False,
        crop_size: int = 512,
        overlap: float = 0.75,
        image_folder: str = "images",
        mask_folder: str = "labels",
        image_mode: str = "L",
    ):
        self.root_dir = Path(root_dir)
        self.split = split.lower()
        self.image_transform = image_transform
        self.mask_transform = mask_transform
        self.augment = bool(augment and self.split == "train")
        self.crop_size = int(crop_size)
        self.overlap = float(overlap)
        self.image_mode = image_mode
        self.image_folder = image_folder
        self.mask_folder = mask_folder

        if self.split not in {"train", "val", "test"}:
            raise ValueError(f"Unknown split: {split}")

        if not (0.0 <= self.overlap < 1.0):
            raise ValueError(f"overlap must be in [0, 1), got {self.overlap}")

        if self.crop_size <= 0:
            raise ValueError(f"crop_size must be > 0, got {self.crop_size}")

        self._check_dataset_structure()

        self.image_dir = self.root_dir / self.split / self.image_folder
        self.mask_dir = self.root_dir / self.split / self.mask_folder

        if not self.image_dir.exists() or not self.mask_dir.exists():
            raise FileNotFoundError(
                f"Missing split folders for split='{self.split}':\n"
                f"  image_dir = {self.image_dir}\n"
                f"  mask_dir  = {self.mask_dir}\n"
                f"Expected dataset structure:\n"
                f"  root/train/images, root/train/labels\n"
                f"  root/val/images,   root/val/labels\n"
                f"  root/test/images,  root/test/labels"
            )

        image_files = self._list_image_files(self.image_dir)
        mask_files = self._list_image_files(self.mask_dir)

        if len(image_files) == 0:
            raise ValueError(f"No image files found under {self.image_dir}")
        if len(mask_files) == 0:
            raise ValueError(f"No mask files found under {self.mask_dir}")

        paired_files = self._build_pairs(image_files, mask_files)
        if len(paired_files) == 0:
            raise ValueError(
                f"No matched image-mask pairs found under {self.image_dir} and {self.mask_dir}"
            )

        self.image_files = [p[0] for p in paired_files]
        self.mask_files = [p[1] for p in paired_files]

        self.train_tiles: List[Tuple[int, int]] = []
        self._train_tile_counts: List[int] = []

        if self.split == "train":
            self._build_train_tile_index()

    def _check_dataset_structure(self):
        missing = []
        for split_name in ("train", "val", "test"):
            for subdir in (self.image_folder, self.mask_folder):
                path = self.root_dir / split_name / subdir
                if not path.exists() or not path.is_dir():
                    missing.append(str(path))

        if missing:
            missing_text = "\n  ".join(missing)
            raise FileNotFoundError(
                f"Dataset root must use the new fixed split structure, but these folders are missing:\n"
                f"  {missing_text}\n"
                f"Expected dataset structure:\n"
                f"  root/train/images, root/train/labels\n"
                f"  root/val/images,   root/val/labels\n"
                f"  root/test/images,  root/test/labels"
            )

    @staticmethod
    def _list_image_files(folder: Path) -> List[str]:
        return sorted(
            [
                p.name for p in folder.iterdir()
                if p.is_file() and p.suffix.lower() in IMG_EXTENSIONS
            ]
        )

    def _image_key(self, filename: str) -> str:
        return Path(filename).stem

    def _mask_key(self, filename: str) -> str:
        return Path(filename).stem

    def _build_pairs(self, image_files: List[str], mask_files: List[str]) -> List[Tuple[str, str]]:
        image_map = {}
        for img_name in image_files:
            key = self._image_key(img_name)
            if key in image_map:
                raise ValueError(f"Duplicate image key detected: {key} from file {img_name}")
            image_map[key] = img_name

        mask_map = {}
        for mask_name in mask_files:
            key = self._mask_key(mask_name)
            if key in mask_map:
                raise ValueError(f"Duplicate mask key detected: {key} from file {mask_name}")
            mask_map[key] = mask_name

        common_keys = sorted(set(image_map.keys()) & set(mask_map.keys()))
        if len(common_keys) == 0:
            raise ValueError("No common keys found between images and masks")

        missing_masks = sorted(set(image_map.keys()) - set(mask_map.keys()))
        missing_images = sorted(set(mask_map.keys()) - set(image_map.keys()))

        if len(missing_masks) > 0:
            print(f"[Warning] {len(missing_masks)} images have no matching masks. Examples: {missing_masks[:5]}")
        if len(missing_images) > 0:
            print(f"[Warning] {len(missing_images)} masks have no matching images. Examples: {missing_images[:5]}")

        return [(image_map[k], mask_map[k]) for k in common_keys]

    def _open_image(self, path: Path) -> Image.Image:
        return Image.open(path).convert(self.image_mode)

    def _open_mask(self, path: Path) -> Image.Image:
        return Image.open(path).convert("L")

    def _build_train_tile_index(self):
        self.train_tiles.clear()
        self._train_tile_counts.clear()

        for img_idx, filename in enumerate(self.image_files):
            image = self._open_image(self.image_dir / filename)
            image_np = np.asarray(image)

            if image_np.ndim == 2:
                image_np = image_np[..., None]

            tiles, _, _ = tile_image(
                image_np,
                tile_size=self.crop_size,
                overlap=self.overlap
            )
            tile_count = len(tiles)
            self._train_tile_counts.append(tile_count)

            for tile_idx in range(tile_count):
                self.train_tiles.append((img_idx, tile_idx))

    def __len__(self):
        if self.split == "train":
            return len(self.train_tiles)
        return len(self.image_files)

    def _apply_augment(self, image: torch.Tensor, mask: torch.Tensor):
        if random.random() > 0.5:
            image = TF.hflip(image)
            mask = TF.hflip(mask)

        if random.random() > 0.7:
            image = TF.vflip(image)
            mask = TF.vflip(mask)

        if random.random() > 0.5:
            angle = random.uniform(-15.0, 15.0)
            image = TF.rotate(
                image,
                angle=angle,
                interpolation=InterpolationMode.BILINEAR,
                fill=0,
            )
            mask = TF.rotate(
                mask,
                angle=angle,
                interpolation=InterpolationMode.NEAREST,
                fill=0,
            )

        return image, mask

    def _transform_pair(self, image: Image.Image, mask: Image.Image):
        if self.image_transform is None or self.mask_transform is None:
            raise ValueError("image_transform and mask_transform must both be provided")

        image = self.image_transform(image)
        mask = self.mask_transform(mask)
        mask = (mask > 0.5).float()
        return image, mask

    def _get_train_tile(self, img_idx: int, tile_idx: int):
        img_path = self.image_dir / self.image_files[img_idx]
        mask_path = self.mask_dir / self.mask_files[img_idx]

        image = self._open_image(img_path)
        mask = self._open_mask(mask_path)
        image, mask = self._transform_pair(image, mask)

        image_np = image.permute(1, 2, 0).cpu().numpy()
        mask_np = mask.squeeze(0).cpu().numpy()[..., None]

        image_tiles, _, _ = tile_image(
            image_np,
            tile_size=self.crop_size,
            overlap=self.overlap
        )
        mask_tiles, _, _ = tile_image(
            mask_np,
            tile_size=self.crop_size,
            overlap=self.overlap
        )

        tile_img = torch.from_numpy(image_tiles[tile_idx]).permute(2, 0, 1).float()
        tile_mask = torch.from_numpy(mask_tiles[tile_idx][:, :, 0]).unsqueeze(0).float()

        if self.augment:
            tile_img, tile_mask = self._apply_augment(tile_img, tile_mask)

        return tile_img, tile_mask

    def _get_full_image(self, idx: int):
        img_path = self.image_dir / self.image_files[idx]
        mask_path = self.mask_dir / self.mask_files[idx]

        image = self._open_image(img_path)
        mask = self._open_mask(mask_path)
        image, mask = self._transform_pair(image, mask)

        filename = img_path.stem
        return image, mask, filename

    def __getitem__(self, idx):
        if self.split == "train":
            img_idx, tile_idx = self.train_tiles[idx]
            return self._get_train_tile(img_idx, tile_idx)

        return self._get_full_image(idx)
