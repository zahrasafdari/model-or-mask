"""Adapter around the pinned, minimally patched upstream U-VAE (numerical features only).

Two strictly separated paths:
* base_loss(x): the upstream training step objective (posterior sees all available
  training values; random re-masking; CRPS-type spline loss + beta * KL). Replicated
  line-for-line from upstream modules/train.py:train_function and checked against it
  in tests/test_uvae_adapter.py.
* predict_target / sample: deployment inference through the CONDITIONAL PRIOR only.
  Inputs are already-masked values plus observed_mask (True = visible); hidden
  entries are overwritten with zeros by upstream input_masking (assignment, not
  multiplication). Latent noise and quantile levels are explicit arguments so attack
  search can use common random numbers and evaluation can use independent draws.
"""
from collections import namedtuple

import torch

from . import upstream
from .scores import crps_fair

EncodedInfo = namedtuple("EncodedInfo", ["num_features", "num_continuous_features", "num_categories"])

# Upstream defaults (main.py / appendix D.1) unless a config overrides them.
UPSTREAM_DEFAULTS = dict(latent_dim=64, beta=0.1, step=0.1, prior_var=0.1, threshold=1e-8,
                         lr=0.002, weight_decay=0.001, batch_size=1024)


class UVAEImputer:
    def __init__(self, d, config=None, device="cpu", patch_sets=("runtime",)):
        self.cfg = {**UPSTREAM_DEFAULTS, **(config or {})}
        self.device = torch.device(device)
        self.patch_sets = tuple(patch_sets)
        model_mod, train_mod = upstream.load(self.patch_sets)
        self._up = train_mod
        self.d = d
        self.model = model_mod.UVAE(self.cfg, EncodedInfo(d, d, []), self.device).to(self.device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.cfg["lr"],
                                           weight_decay=self.cfg["weight_decay"])
        self.delta = self.model.delta[0]

    # ------------------------------------------------------------------ inference
    def _context(self, values, observed_mask):
        # input_masking assigns 0 to hidden cells -> hidden values (even NaN) cannot leak.
        return self._up.input_masking(values, observed_mask, self.model)

    def _decode(self, values, observed_mask, z_noise):
        """z ~ conditional prior; returns (gamma, beta) lists for [B*S] rows."""
        B, S, _ = z_noise.shape
        mean, logvar = self.model.get_prior(self._context(values, observed_mask))
        z = mean[:, None, :] + torch.exp(logvar / 2)[:, None, :] * z_noise
        gamma, beta, _ = self.model.quantile_parameter(z.reshape(B * S, -1))
        return gamma, beta

    def predict_target(self, values, observed_mask, j, z_noise, alpha=None):
        """Predictive distribution of feature j from the conditional prior.

        values/observed_mask: [B, d]; z_noise: [B, S, latent]; alpha: [B, S] in (0,1).
        Returns knots [B, S, L+1] (=Q_z(delta_k)) and, if alpha given, samples [B, S]
        x = Q_z(alpha) drawn with upstream quantile_function.
        """
        B, S, _ = z_noise.shape
        gamma, beta = self._decode(values, observed_mask, z_noise)
        knots = torch.cat([self.model.quantile_function(
            self.delta[k].expand(B * S, 1), gamma, beta, j) for k in range(len(self.delta))], 1)
        samples = None
        if alpha is not None:
            samples = self.model.quantile_function(alpha.reshape(B * S, 1), gamma, beta, j).reshape(B, S)
        return knots.reshape(B, S, -1), samples

    @torch.no_grad()
    def sample(self, context_values, observed_mask, n_samples, generator):
        """Recommended API: iid predictive draws for all features, [B, S, d]."""
        B = context_values.shape[0]
        zn = torch.randn(B, n_samples, self.cfg["latent_dim"], generator=generator).to(self.device)
        gamma, beta = self._decode(context_values, observed_mask, zn)
        out = []
        for j in range(self.d):
            a = torch.rand(B * n_samples, 1, generator=generator).to(self.device)
            out.append(self.model.quantile_function(a, gamma, beta, j))
        return torch.cat(out, 1).reshape(B, n_samples, self.d)

    # ------------------------------------------------------------------ training
    def base_loss(self, x_batch):
        """Upstream U-VAE objective for one batch (uses the global torch RNG like upstream)."""
        up, model, config = self._up, self.model, self.cfg
        mask = torch.rand_like(x_batch) > torch.rand(x_batch.size(0), 1).to(self.device)
        nan_mask = ~x_batch.isnan()
        input_mask = nan_mask
        conditional_mask = nan_mask & mask
        output_mask = nan_mask & (~mask)
        input_batch = up.input_masking(x_batch, input_mask, model)
        conditional_batch = up.input_masking(x_batch, conditional_mask, model)
        output_batch = up.output_masking(x_batch, output_mask, model)

        z, mean, logvar, gamma, beta, logit = model(input_batch)
        prior_mean, prior_logvar = model.get_prior(conditional_batch)

        alpha_tilde_list = model.quantile_inverse(output_batch, gamma, beta)
        recon = 0
        for j in range(model.EncodedInfo.num_continuous_features):
            crps = up.continuous_CRPS(model, output_batch, alpha_tilde_list, gamma, beta, j)
            crps = crps[output_mask[:, j]].sum() / x_batch.size(0)
            if not crps.isnan():
                recon += crps
        KL = (torch.pow(mean - prior_mean, 2) / prior_logvar.exp()).sum(dim=1)
        KL += prior_logvar.sum(dim=1) - logvar.sum(dim=1)
        KL += (logvar.exp() / prior_logvar.exp()).sum(dim=1)
        KL -= config["latent_dim"]
        KL *= 0.5
        KL = 1 * KL.mean()
        loss = recon + config["beta"] * KL
        return loss, {"recon_surrogate": float(recon.detach()), "KL": float(KL.detach())}

    def prior_score_loss(self, x_batch, observed_mask, j, z_noise, alpha):
        """0.5 * mean fair CRPS of the prior-predictive for target j (differentiable).

        The 0.5 factor matches the per-cell gradient scale of upstream's
        continuous_CRPS, which equals 0.5 * (CRPS + y) (see docs/upstream_audit.md).
        Hidden truth enters only as the scored target y, never as model input.
        """
        values = torch.where(observed_mask, x_batch, torch.zeros_like(x_batch))
        _, samples = self.predict_target(values, observed_mask, j, z_noise, alpha)
        return 0.5 * crps_fair(samples, x_batch[:, j]).mean()

    # ------------------------------------------------------------------ checkpoints
    def state(self):
        return {"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                "config": self.cfg, "d": self.d, "patch_sets": list(self.patch_sets),
                "upstream_commit": upstream.upstream_commit(),
                "patch_sha256": upstream.patch_hash(self.patch_sets)}

    def save_checkpoint(self, path, **extra):
        torch.save({**self.state(), **extra}, path)

    @torch.no_grad()
    def init_from(self, model_state):
        """Copy every shared initial parameter from another variant's state dict.

        Same-shape tensors are copied. A widened prior output layer (mean + log-variance)
        receives the source's mean rows; its log-variance rows keep the patch's constant
        start. Returns the names that were not (fully) copied.
        """
        own = self.model.state_dict()
        partial, missing = [], []
        for name, t in own.items():
            src = model_state.get(name)
            if src is not None and src.shape == t.shape:
                t.copy_(src)
            elif src is not None and t.shape[0] == 2 * src.shape[0] and t.shape[1:] == src.shape[1:]:
                t[:src.shape[0]].copy_(src)
                partial.append(name)
            else:
                missing.append(name)
        return {"partially_copied": partial, "not_copied": missing}

    def load_state(self, state):
        assert state["patch_sha256"] == upstream.patch_hash(self.patch_sets), "patch mismatch"
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])

    @classmethod
    def load_checkpoint(cls, path, device="cpu"):
        state = torch.load(path, map_location=device, weights_only=False)
        obj = cls(state["d"], state["config"], device, state["patch_sets"])
        obj.load_state(state)
        return obj, state
