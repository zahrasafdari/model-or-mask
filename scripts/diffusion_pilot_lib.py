"""Diffusion pilot (EXPLORATORY): the oracle patch attack on a pretrained diffusion inpainter.

Not part of the frozen Stage 3 / Stage 3b experiments. This module lives in scripts/ (not src/) because
Stage 3's freeze hashes every src/*.py: a new file there would break that freeze's verification.
It imports the repository's scoring code (src/energy_scores.py) and placement code unchanged.

Model: RePaint (Lugmayr et al., CVPR 2022) sampling with diffusers' RePaintScheduler on the pretrained
unconditional DDPM google/ddpm-ema-celebahq-256 (UNet2DModel, 256x256, trained on CelebA-HQ).

Geometry (same relative attack budget as the VAEAC experiments):
* Each image is the SAME 128x128 centre crop of the aligned CelebA image that the VAEAC cache uses
  (src/image_data.preprocess: CenterCrop(128) then resize), resized to 256x256 (bicubic, clamped to
  [-1, 1], stored as uint8 like the 64x64 cache). The 256x256 image is built BEFORE any mask exists, so
  no interpolation can carry hidden values of a masked image into its visible pixels.
* Placement p in 0..63 is grid cell (p // 8, p % 8) of an 8x8 grid of 32x32 cells: pixels
  [32 r, 32 r + 32) x [32 c, 32 c + 32), exactly the region of 64x64 cell p scaled by 4.
  Relative hidden area 1/64, as for VAEAC. The fixed placement is 27, random placements use
  src/patch_masks.random_placements with the VAEAC stream, so both models see the same squares.
* Primary scoring space: the hidden 32x32x3 patch average-pooled 4x4 -> 8x8x3 = 192 values in [-1, 1]
  (channel-major, row, col; the same D and pixel scale as VAEAC). Pooling stays inside the cell.
  Secondary: the native 32x32x3 = 3072 values, reported per sqrt(D).

Mask convention: the repository uses observed = True (visible). diffusers' RePaintScheduler.step uses
mask * known + (1 - mask) * generated, i.e. mask 1.0 = keep the known image: the same convention, passed
as a float [n, 1, H, W]. Hidden pixels are ALSO set to 0 by assignment before the sampler sees the image.

Randomness: every draw has its own torch.Generator, seeded from sha256(stream, image id, draw index). Search
draws are common random numbers across the 64 placements of an image (the seed does not include the
placement); scoring draws are common across regimes of an image and come from a different stream. A draw
therefore never depends on batch size, batch composition or processing order. (diffusers' RePaintPipeline
switches to generator[0] for the whole batch after the initial noise, so it is NOT used for evaluation.)
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import patch_masks  # noqa: E402
from src.energy_scores import energy_score_fair, pixel_metrics, psnr  # noqa: E402

RES = 256
CELL = 32
GRID = 8
POOL = CELL // patch_masks.PATCH  # 4
D_POOLED = 3 * patch_masks.PATCH * patch_masks.PATCH  # 192
D_NATIVE = 3 * CELL * CELL  # 3072


# ---------------------------------------------------------------- geometry
def cell_slices(p):
    r, c = divmod(int(p), GRID)
    return slice(CELL * r, CELL * r + CELL), slice(CELL * c, CELL * c + CELL)


def observed_mask256(placements):
    """bool [n, 1, 256, 256], False on each image's hidden 32x32 cell."""
    placements = torch.as_tensor(placements).reshape(-1)
    m = torch.ones(len(placements), 1, RES, RES, dtype=torch.bool)
    for i, p in enumerate(placements.tolist()):
        r, c = cell_slices(p)
        m[i, :, r, c] = False
    return m


def sanitize(images, mask):
    """Hidden pixels set to 0 by assignment (never by multiplication)."""
    return torch.where(mask.expand_as(images), images, torch.zeros_like(images))


def extract_native(images, placements):
    """[n, 3, 256, 256] -> [n, 3072] contents of each row's cell (channel-major, row, col)."""
    out = []
    for i, p in enumerate(torch.as_tensor(placements).reshape(-1).tolist()):
        r, c = cell_slices(p)
        out.append(images[i, :, r, c].reshape(-1))
    return torch.stack(out)


def pool_native(native):
    """[..., 3072] native cell -> [..., 192]: 4x4 average pooling inside the cell (channel-major, row, col)."""
    lead = native.shape[:-1]
    x = native.reshape(-1, 3, CELL, CELL)
    return F.avg_pool2d(x, POOL).reshape(*lead, D_POOLED)


# ---------------------------------------------------------------- data
def load_256(names, rows, celeba_dir):
    """uint8 [n, 256, 256, 3] from the aligned JPEGs: CenterCrop(128) (as the VAEAC cache) -> 256 bicubic."""
    from PIL import Image
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms import functional as TF
    out = np.empty((len(rows), RES, RES, 3), np.uint8)
    for k, i in enumerate(rows):
        img = Image.open(Path(celeba_dir) / "img_align_celeba" / names[int(i)]).convert("RGB")
        img = TF.center_crop(img, 128)
        t = TF.pil_to_tensor(img).float()[None] / 255.0
        t = TF.resize(t, [RES, RES], interpolation=InterpolationMode.BICUBIC, antialias=True).clamp(0, 1)
        out[k] = (t[0].permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    return out


def to_tensor(uint8_hwc):
    """uint8 [n, H, W, 3] -> float [n, 3, H, W] in [-1, 1]."""
    x = torch.as_tensor(np.asarray(uint8_hwc)).permute(0, 3, 1, 2).float() / 255.0
    return x * 2 - 1


# ---------------------------------------------------------------- keyed randomness
def draw_seed(stream, image_id, draw):
    h = hashlib.sha256(f"{int(stream)}:{int(image_id)}:{int(draw)}".encode()).hexdigest()
    return int(h[:15], 16)


def generators(seeds, device):
    gdev = "cuda" if torch.device(device).type == "cuda" else "cpu"
    return [torch.Generator(device=gdev).manual_seed(int(s)) for s in seeds]


# ---------------------------------------------------------------- sampler
class RePaintSampler:
    """RePaint with diffusers' RePaintScheduler and the pretrained UNet; one generator per draw."""

    def __init__(self, model_id, revision, device, steps, jump_length, jump_n_sample, eta, precision="fp16"):
        from diffusers import RePaintScheduler, UNet2DModel
        self.device = torch.device(device)
        self.unet = UNet2DModel.from_pretrained(model_id, revision=revision).to(self.device).eval()
        self.sched = RePaintScheduler.from_pretrained(model_id, revision=revision)
        self.cfg = {"steps": int(steps), "jump_length": int(jump_length), "jump_n_sample": int(jump_n_sample),
                    "eta": float(eta), "precision": precision}
        self.sched.set_timesteps(self.cfg["steps"], self.cfg["jump_length"], self.cfg["jump_n_sample"], self.device)
        self.sched.eta = self.cfg["eta"]
        self.timesteps = self.sched.timesteps.clone()
        self.amp = None
        self.half = False
        if precision in ("fp16", "bf16") and self.device.type == "cuda":
            self.amp = torch.float16 if precision == "fp16" else torch.bfloat16
        elif precision == "fp16_weights" and self.device.type == "cuda":
            # UNet weights stored in fp16 once (no per-call autocast casts), channels_last layout;
            # the scheduler arithmetic and the sample x stay fp32.
            self.half = True
            self.unet = self.unet.half().to(memory_format=torch.channels_last)
            torch.backends.cudnn.benchmark = True

    def n_unet_evals(self):
        t_last, n = int(self.timesteps[0]) + 1, 0
        for t in self.timesteps.tolist():
            n += int(t < t_last)
            t_last = t
        return n

    @torch.no_grad()
    def sample(self, x0, mask, seeds):
        """x0 [B,3,256,256] in [-1,1] (sanitized), mask bool [B,1,256,256] (True = observed), seeds [B].
        Returns the final images [B,3,256,256] float32 in [-1, 1]."""
        from diffusers.utils.torch_utils import randn_tensor
        gens = generators(seeds, self.device)
        x0 = x0.to(self.device, torch.float32)
        m = mask.to(self.device, torch.float32)
        x = randn_tensor(x0.shape, generator=gens, device=self.device, dtype=torch.float32)
        t_last = int(self.timesteps[0]) + 1
        for t in self.timesteps.tolist():
            if t < t_last:
                if self.half:
                    eps = self.unet(x.half().contiguous(memory_format=torch.channels_last), t).sample
                elif self.amp is not None:
                    with torch.autocast("cuda", dtype=self.amp):
                        eps = self.unet(x, t).sample
                else:
                    eps = self.unet(x, t).sample
                x = self.sched.step(eps.float(), t, x, x0, m, gens).prev_sample
            else:
                x = self.sched.undo_step(x, t_last, gens)
            t_last = t
        return x.clamp(-1, 1)


# ---------------------------------------------------------------- jobs
def run_jobs(sampler, images, jobs, batch, keep_full=(), log=None):
    """jobs: list of (image_id, placement, stream, draw). images: {image_id: float [3,256,256]}.
    Returns {job: native patch float16 [3072]} and {job: full image uint8} for jobs in keep_full."""
    out, full = {}, {}
    t0 = time.perf_counter()
    for s in range(0, len(jobs), batch):
        jb = jobs[s:s + batch]
        x = torch.stack([images[j[0]] for j in jb])
        pl = torch.tensor([j[1] for j in jb])
        om = observed_mask256(pl)
        seeds = [draw_seed(j[2], j[0], j[3]) for j in jb]
        y = sampler.sample(sanitize(x, om), om, seeds).cpu()
        nat = extract_native(y, pl)
        for k, j in enumerate(jb):
            out[j] = nat[k].half()
            if j in keep_full:
                full[j] = ((y[k].permute(1, 2, 0) + 1) * 127.5).round().clamp(0, 255).byte().numpy()
        if log is not None:
            log(f"  jobs {s + len(jb)}/{len(jobs)}  {time.perf_counter() - t0:.0f}s")
    return out, full


def score(samples_native, truth_native):
    """samples [n, S, 3072], truth [n, 3072] (float). Primary metrics on the pooled 192-dim patch."""
    sp, tp = pool_native(samples_native.float()), pool_native(truth_native.float())
    pm = pixel_metrics(sp, tp)
    return {"es": energy_score_fair(sp, tp), "rmse": pm["rmse"], "pix_cov90": pm["coverage"],
            "pix_width90": pm["width"], "psnr": psnr(pm["mean_completion"], tp),
            "es_native_per_sqrtD": energy_score_fair(samples_native.float(), truth_native.float()) / D_NATIVE ** 0.5}


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=False) + "\n")
