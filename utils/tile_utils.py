import math
import numpy as np


def tile_image(image: np.ndarray, tile_size: int = 512, overlap: float = 0.75):
    if image.ndim != 3:
        raise ValueError(f"image must be HWC, got shape {image.shape}")
    if not (0 <= overlap < 1):
        raise ValueError("overlap must be in [0, 1)")

    stride = max(1, int(tile_size * (1 - overlap)))
    h, w, c = image.shape

    n_h = math.ceil((h - tile_size) / stride) if h > tile_size else 0
    n_w = math.ceil((w - tile_size) / stride) if w > tile_size else 0
    h_pad = max(tile_size, tile_size + n_h * stride)
    w_pad = max(tile_size, tile_size + n_w * stride)

    pad_h = h_pad - h
    pad_w = w_pad - w

    image_padded = np.pad(
        image,
        ((0, pad_h), (0, pad_w), (0, 0)),
        mode="constant",
        constant_values=0,
    )

    tiles = []
    coords = []
    for y in range(0, h_pad - tile_size + 1, stride):
        for x in range(0, w_pad - tile_size + 1, stride):
            tiles.append(image_padded[y:y + tile_size, x:x + tile_size])
            coords.append((x, y, x + tile_size, y + tile_size))

    return tiles, coords, (pad_h, pad_w)


def merge_tiles(
    tiles,
    pad_shape,
    orig_shape,
    tile_size: int = 512,
    overlap: float = 0.75,
):
    if not tiles:
        raise ValueError("tiles must not be empty")

    stride = max(1, int(tile_size * (1 - overlap)))
    orig_h, orig_w = orig_shape
    pad_h, pad_w = pad_shape
    h_pad = orig_h + pad_h
    w_pad = orig_w + pad_w

    merged = np.zeros((h_pad, w_pad), dtype=np.float32)
    count = np.zeros((h_pad, w_pad), dtype=np.float32)

    xx = np.linspace(-1, 1, tile_size)
    yy = np.linspace(-1, 1, tile_size)
    xv, yv = np.meshgrid(xx, yy, indexing="xy")
    sigma = 0.4
    gauss = np.exp(-(xv ** 2 + yv ** 2) / (2 * sigma ** 2)).astype(np.float32)
    gauss /= gauss.max()

    idx = 0
    for y in range(0, h_pad - tile_size + 1, stride):
        for x in range(0, w_pad - tile_size + 1, stride):
            tile = np.asarray(tiles[idx], dtype=np.float32)
            merged[y:y + tile_size, x:x + tile_size] += gauss * tile
            count[y:y + tile_size, x:x + tile_size] += gauss
            idx += 1

    count = np.where(count < 1e-6, 1.0, count)
    merged = merged / count
    return merged[:orig_h, :orig_w]
