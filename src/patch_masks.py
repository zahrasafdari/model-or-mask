"""Single-patch masks on an 8x8 grid of 8x8 patches over 64x64x3 images.

Convention: observed_mask = True means VISIBLE (as everywhere in this repository).
Placement p in 0..63 is grid cell (row p // 8, col p % 8), hiding pixels
[8*row, 8*row + 8) x [8*col, 8*col + 8) in all 3 channels: exactly 192 hidden dimensions.
No ragged or edge-clipped patches exist. The canonical "fixed" placement is grid cell (3, 3)
(pixels 24..31), one of the four cells touching the image centre (31.5, 31.5); fixed by
declaration, not by data.
Random placements are keyed by (stream, image id) so they are identical for every arm.
"""
import torch

GRID = 8
PATCH = 8
SIZE = GRID * PATCH
N_PLACEMENTS = GRID * GRID
HIDDEN_DIMS = 3 * PATCH * PATCH
FIXED_PLACEMENT = 3 * GRID + 3


def patch_slices(p):
    r, c = divmod(int(p), GRID)
    return slice(PATCH * r, PATCH * r + PATCH), slice(PATCH * c, PATCH * c + PATCH)


def flat_index(placements):
    """[n, 192] indices into a flattened [3*64*64] image for each row's placement."""
    base = torch.arange(3 * SIZE * SIZE).reshape(3, SIZE, SIZE)
    rows = []
    for p in torch.as_tensor(placements).reshape(-1).tolist():
        r, c = patch_slices(p)
        rows.append(base[:, r, c].reshape(-1))
    return torch.stack(rows)


def observed_mask(placements, channels=3):
    """bool [n, C, 64, 64], False on each image's hidden patch."""
    placements = torch.as_tensor(placements).reshape(-1)
    m = torch.ones(len(placements), channels, SIZE, SIZE, dtype=torch.bool)
    for i, p in enumerate(placements.tolist()):
        r, c = patch_slices(p)
        m[i, :, r, c] = False
    return m


def extract_patch(images, p):
    """[n, 3, 64, 64] -> [n, 192] contents of placement p (channel-major, row, col)."""
    r, c = patch_slices(p)
    return images[:, :, r, c].reshape(images.shape[0], -1)


def sanitize(images, mask):
    """Hidden pixels set to 0 by assignment (never by multiplication: NaN * 0 is NaN)."""
    return torch.where(mask, images, torch.zeros_like(images))


def assert_legal(mask):
    hidden = ~mask
    n = mask.shape[0]
    assert (hidden.reshape(n, -1).sum(1) == HIDDEN_DIMS).all(), "each mask must hide exactly one 8x8x3 patch"
    for i in range(n):
        idx = hidden[i, 0].nonzero()
        r0, c0 = idx.min(0).values.tolist()
        assert r0 % PATCH == 0 and c0 % PATCH == 0, "patch must be grid-aligned"
        assert hidden[i, :, r0:r0 + PATCH, c0:c0 + PATCH].all()


def random_placements(image_ids, stream_seed):
    """Uniform placement per image, keyed by (stream, image id): identical across arms and batching."""
    out = []
    for i in torch.as_tensor(image_ids).tolist():
        g = torch.Generator().manual_seed(int(stream_seed) * 1_000_003 + int(i))
        out.append(int(torch.randint(N_PLACEMENTS, (1,), generator=g)))
    return torch.tensor(out)
