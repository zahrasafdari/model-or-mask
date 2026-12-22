"""Adapter around the pinned, minimally patched upstream VAEAC for single-patch inpainting.

Conventions:
* Images are [n, 3, 64, 64] in upstream's scale (ToTensor then Normalize(0.5, 0.5): [-1, 1]).
* Our masks follow the repository convention observed_mask = True means VISIBLE.
  Upstream VAEAC uses the opposite (mask = 1 means unobserved); `to_upstream_mask` converts.
Two strictly separated paths:
* base_loss: upstream's training step objective, -batch_vlb(batch, mask).mean() / vlb_scale,
  using the proposal network on the full training image (training rows only).
* sample_patch / predictive_es_loss: inference through the conditional PRIOR only. Hidden pixels
  are zeroed by assignment (upstream make_observed) before any network sees them. Latent and
  pixel noise are explicit arguments (common random numbers, independent scoring streams).
  Sampling runs the networks in eval() mode (BatchNorm running statistics) so that a prediction
  depends only on its own masked image; upstream's inpaint.py samples in train mode, which makes
  predictions depend on the rest of the batch. This is a deliberate, documented deviation.
The predictive distribution includes latent AND pixel (Gaussian decoder) noise.
"""
import torch

from . import vaeac_celeba64 as arch
from . import vaeac_upstream


def to_upstream_mask(observed_mask):
    """bool [n, 3, H, W] visible -> float upstream mask (1 = unobserved)."""
    return (~observed_mask).float()


class VAEACImputer:
    def __init__(self, device="cpu", patch_sets=("runtime",)):
        self.mods = vaeac_upstream.load(patch_sets)
        self.patch_sets = tuple(patch_sets)
        self.device = torch.device(device)
        prob = self.mods["prob_utils"]
        proposal, prior, generative = arch.build_networks(self.mods)
        self.model = self.mods["VAEAC"].VAEAC(prob.GaussianLoss(arch.MIN_SIGMA), proposal, prior, generative).to(self.device)
        self.optimizer = arch.optimizer(self.model.parameters())
        self.vlb_scale_factor = arch.VLB_SCALE_FACTOR
        self.latent_dim = 256

    # ------------------------------------------------------------------ training
    def base_loss(self, batch, upstream_mask):
        """Exactly upstream train.py's per-batch loss (global RNG for proposal.rsample)."""
        vlb = self.model.batch_vlb(batch, upstream_mask).mean()
        return -vlb / self.vlb_scale_factor, float(vlb.detach())

    # ------------------------------------------------------------------ inference
    def _prior(self, values, observed_mask):
        _, prior = self.model.make_latent_distributions(values, to_upstream_mask(observed_mask), no_proposal=True)
        return prior

    def _generate(self, prior, z_noise):
        """z_noise [n, S, 256, 1, 1] -> Gaussian params [n, S, 6, H, W] (decoder skip memory repeated S times)."""
        n, S = z_noise.shape[:2]
        latent = prior.mean[:, None] + prior.scale[:, None] * z_noise
        storage = self.mods["nn_utils"].MemoryLayer.storage
        saved = dict(storage)
        try:
            for k, v in saved.items():
                storage[k] = v.repeat_interleave(S, 0)
            params = self.model.generative_network(latent.reshape(n * S, *latent.shape[2:]))
        finally:
            storage.clear()
            storage.update(saved)
        return params.reshape(n, S, *params.shape[1:])

    def patch_distribution(self, values, observed_mask, placements, z_noise):
        """Per-draw Gaussian mean/scale of each row's hidden patch: ([n, S, D], [n, S, D]), D = 192.

        placements [n]: grid index of each row's hidden patch (rows may differ).
        """
        from .patch_masks import flat_index
        prior = self._prior(values, observed_mask)
        params = self._generate(prior, z_noise)
        d = params.shape[2] // 2
        n, S = params.shape[:2]
        idx = flat_index(placements).to(params.device)[:, None, :].expand(n, S, -1)
        mu = params[:, :, :d].reshape(n, S, -1).gather(-1, idx)
        sigma = torch.nn.functional.softplus(params[:, :, d:]).clamp(min=arch.MIN_SIGMA).reshape(n, S, -1).gather(-1, idx)
        return mu, sigma

    @torch.no_grad()
    def sample_patch(self, values, observed_mask, placements, z_noise, pix_noise):
        """iid predictive draws of each row's hidden patch, [n, S, D]; networks in eval mode."""
        was_training = self.model.training
        self.model.eval()
        try:
            mu, sigma = self.patch_distribution(values, observed_mask, placements, z_noise)
        finally:
            self.model.train(was_training)
        return mu + sigma * pix_noise, mu, sigma

    def predictive_es_loss(self, values, observed_mask, placements, target, z_noise, pix_noise):
        """Differentiable fair energy score of the prior-predictive of the hidden patch (train mode).

        target [n, D] is used only as the scored outcome, never as a network input.
        """
        from .energy_scores import energy_score_fair
        mu, sigma = self.patch_distribution(values, observed_mask, placements, z_noise)
        return energy_score_fair(mu + sigma * pix_noise, target).mean()

    # ------------------------------------------------------------------ checkpoints
    def state(self):
        return {"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                **vaeac_upstream.provenance(self.patch_sets), "architecture": "src/vaeac_celeba64.py"}

    def save_checkpoint(self, path, **extra):
        torch.save({**self.state(), **extra}, path)

    def load_state(self, state):
        assert state["patch_sha256"] == vaeac_upstream.patch_hash(self.patch_sets), "patch mismatch"
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])

    @classmethod
    def load_checkpoint(cls, path, device="cpu"):
        state = torch.load(path, map_location=device, weights_only=False)
        obj = cls(device, tuple(state["patch_sets"]))
        obj.load_state(state)
        return obj, state
