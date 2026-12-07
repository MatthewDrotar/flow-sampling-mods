from collections.abc import Callable
from functools import partial

import numpy as np
import torch
from easydict import EasyDict as edict
from torch import Tensor
from tqdm import tqdm
from trellis2.models.sparse_structure_vae import (
    SparseStructureDecoder,
    SparseStructureEncoder,
)
from trellis2.pipelines.samplers import FlowEulerSampler

from sampling_mod.utils.utils import MultiConditioningMethod


class MySSFlowEulerCfgSampler(FlowEulerSampler):
    """
    Generate samples from a flow-matching model using Euler sampling with classifier-free guidance.
    """

    def __init__(self, sigma_min: float):
        super().__init__(sigma_min)

    def cfg_baseline(self, u: Callable, x_t, t, w, cond, neg_cond, **kwargs):
        v_cond = u(x_t, t, cond)
        v_uncond = u(x_t, t, neg_cond)
        # v = w * v_cond + (1 - w) * v_uncond  -- original formulation
        v = v_uncond + w * (v_cond - v_uncond)
        return v, v_cond, v_uncond

    def cfg_multicond_alternating(self, u: Callable, x_t, t, w, cond, neg_cond, sample_index, **kwargs):
        assert cond.ndim == 4, f'mult_cond required cond ndim=4 (shape of B, V, F, HW). Got ndim = {cond.ndim}'
        cond_img_count = cond.shape[1]

        # loop through conditions on each step
        # ex) with 2 conditions, even steps use condition 1, odd steps use condition 2
        cond_idx = sample_index % cond_img_count
        single_cond = cond[:, cond_idx]
        return self.cfg_baseline(u, x_t, t, w, single_cond, neg_cond, **kwargs)

    def cfg_multicond_masked_avg(self, u: Callable, x_t, t, w, cond, neg_cond, sample_index, **kwargs):
        assert cond.ndim == 4, f'mult_cond required cond ndim=4 (shape of B, V, F, HW). Got ndim = {cond.ndim}'
        cond_img_count = cond.shape[1]

        # masked areas (analogous to areas where patches overlap) use the average conditioning scheme
        v_conds = []
        for i in range(cond_img_count):
            cond_i = cond[:, i]
            v_cond_i = u(x_t, t, cond_i)
            v_conds.append(v_cond_i)
        v_avg_cond = sum(v_conds) / len(v_conds)

        # unmasked areas (analogous to areas without patch overlap) use the alternating conditioning scheme
        alt_cond_idx = sample_index % cond_img_count
        v_alt_cond = v_conds[alt_cond_idx]

        # use v_avg_cond in the mask-occupied areas and v_alt_cond in the mask-unoccupied areas.
        occupancy_mask = kwargs.get('cond_mask_16').unsqueeze(1)
        v_cond = (v_avg_cond * occupancy_mask) + v_alt_cond * (1 - occupancy_mask)
        v_uncond = u(x_t, t, neg_cond)
        v = v_uncond + w * (v_cond - v_uncond)
        return v, v_cond, v_uncond

    def cfg_multicond_additive(self, u: Callable, x_t, t, w, cond, neg_cond, sample_index: int, alt_weight: float = 1.0, **kwargs):
        assert cond.ndim == 4, f'mult_cond required cond ndim=4 (shape of B, V, F, HW). Got ndim = {cond.ndim}'
        cond_img_count = cond.shape[1]

        # predict v for each condition
        v_conds = []
        for i in range(cond_img_count):
            cond_i = cond[:, i]
            v_cond_i = u(x_t, t, cond_i)
            v_conds.append(v_cond_i)

        v_uncond = u(x_t, t, neg_cond)

        # Allow for different weights per condition image
        # We could adjust weights per sampling step too, similar to the alternating method but with adjustable scaling.
        primary_weight = 1.0 * w
        secondary_weight = alt_weight * w
        ws = [primary_weight if sample_index % cond_img_count == i else secondary_weight for i in range(cond_img_count)]
        v = v_uncond + sum(w * (v_cond - v_uncond) for v_cond, w in zip(v_conds, ws))

        # We need to return a single v_cond for cfg_rescaling(), so provide the average v_cond a "reference" v_cond
        weight_sum = sum(ws)
        v_cond_ref = sum(w * v_cond for v_cond, w in zip(v_conds, ws)) / weight_sum

        return v, v_cond_ref, v_uncond

    def cfg_multicond_orthogonal(self, u: Callable, x_t, t, w, cond, neg_cond, **kwargs):
        raise NotImplementedError(
            "This method is not implemented yet. The idea is to use something like linalg.qr to find orthogonal vector, but only the feature dim (8) should be ortho and there are also 3 spatial dimensions.")

    def _x0_to_xt(self, x_0: Tensor, v: Tensor, t: float) -> Tensor:
        return x_0 + (self.sigma_min + (1 - self.sigma_min) * t) * v

    def _x0_to_v_eci(self, x_0: Tensor, x_1: Tensor, t: float) -> Tensor:
        x_t = (t * x_1) + ((1 - t) * x_0)
        return self._xstart_to_pred(x_t, t, x_0)

    def mask_constraint_voxel_space(self, x_t: Tensor, x_0: Tensor, t: float, v: Tensor, **kwargs) -> tuple[Tensor, Tensor]:
        # NOTE: this doesn't work well, probably because encoder(decoder(latent_pred)) != latent_pred, throwing off the sampling trajectory.
        #       Doing this just prevents any voxels from every being predicted because the flow keeps getting reset.
        occupancy_mask: Tensor = kwargs.get('cond_mask_64')
        decoder: SparseStructureDecoder = kwargs.get('decoder_model')
        encoder: SparseStructureEncoder = kwargs.get('encoder_model')

        decoded = decoder(x_0)
        voxel_pred = (decoded > 0).float()
        # only modify voxels where voxel_pred is > 0 and occupancy_mask == 0
        mod_mask = ((voxel_pred[0, 0] > 0.5).float() * (occupancy_mask[0] <= 0.5).float()) > 0
        voxel_pred_masked = torch.where(condition=mod_mask, input=occupancy_mask[None], other=voxel_pred)
        masked_x0 = encoder(voxel_pred_masked)
        v = self._xstart_to_pred(x_t, t, masked_x0)
        return masked_x0, v

    def mask_constraint_latent_space(self, x_t: Tensor, x_0: Tensor, t: float, v: Tensor, mask_source: str, **kwargs) -> tuple[Tensor, Tensor]:
        # occupancy_mask = 1 where possibly occupied, 0 where definitely not occupied
        # cond_mask_latent = latent for the occupancy mask voxels
        # empty_grid_latent = latent for completely empty space

        occupancy_mask: Tensor = kwargs.get('cond_mask_16').unsqueeze(1)  # NOTE: latent resolution is 16x16x16 so use the cond_mask_16
        if mask_source == 'mask':
            latent_mask: Tensor = kwargs.get('cond_mask_latent')
        elif mask_source == 'empty':
            latent_mask: Tensor = kwargs.get('empty_grid_latent')
        else:
            raise ValueError(f'Unknown mask_source: {mask_source}')

        # masked_x0 = x_0 where possibly occupied space, latent_mask where definitely empty space
        masked_x0 = torch.where(condition=occupancy_mask > 0, input=x_0, other=latent_mask)
        v = self._xstart_to_pred(x_t, t, masked_x0)
        return masked_x0, v

    def mask_gradient_voxel_space(self, x_t: Tensor, x_0: Tensor, t: float, v: Tensor, guidance_reward_scale: float, **kwargs) -> tuple[Tensor, Tensor]:
        decoder_model = kwargs.get('decoder_model')
        gt = kwargs.get('cond_mask_64')

        # Run the current state of prediction through the decoder with gradients enabled
        decoder_model.requires_grad_(True)
        decoder_model.zero_grad()
        x_0.requires_grad = True
        gt.requires_grad = True
        with torch.enable_grad():
            # decoder_model() expects shape [B, F, X, Y, Z] and outputs [B, 1, X, Y, Z] because there is only 1 "occupied" feature that is decoded.
            pred_occupancy_grid_x_0 = decoder_model(x_0)
            pred_occupancy_grid_x_0 = pred_occupancy_grid_x_0.squeeze(1)  # squeeze out the feature dimension for 'loss' comparison
            # Move all predicted occupancy values close to 0 or 1 before comparing with the mask, in a gradient-friendly way
            pred_decoded_empties = torch.sigmoid(-pred_occupancy_grid_x_0 * 10.0)

            # Flip the mask 'occupancy' grid to an 'unoccupancy' grid
            gt_empties = (1.0 - gt).to(pred_occupancy_grid_x_0.device)

            # Error is only in the places where gt says 0 and pred says 1.
            # Error is only in the places where gt_empties says 1 and pred_empties says 0.
            #   1 - 0 -> 1
            #   0 - 1 -> 0
            #   1 - 1 -> 0
            #   0 - 0 -> 0
            # so this works out to a ReLU of (gt_empties - pred_empties)
            error = torch.relu(gt_empties - pred_decoded_empties)
            loss = error.sum()
            loss.backward()  # computes gradients

            nudge = x_0.grad
            x_0.requires_grad = False
            gt.requires_grad = False

            if nudge is None:
                print("WARNING: pred_x_0.grad is None! check differentiability.")
            elif nudge.isnan().any():
                print("WARNING: pred_x_0.grad has nans! check scaling.")
            else:
                # use gradients to adjust latent toward the direction of the mask constraint
                nudge = nudge * guidance_reward_scale * t
                x_0 = x_0 - nudge
                v = self._xstart_to_pred(x_t, t, x_0)

        decoder_model.requires_grad_(False)
        return x_0, v

    @torch.no_grad()
    def _rescale_cfg(self, pred_v, pred_v_cond, pred_v_uncond, x_t, t, guidance_rescale):
        x_0_pos = self._pred_to_xstart(x_t, t, pred_v_cond)
        x_0_cfg = self._pred_to_xstart(x_t, t, pred_v)
        std_pos = x_0_pos.std(dim=list(range(1, x_0_pos.ndim)), keepdim=True)
        std_cfg = x_0_cfg.std(dim=list(range(1, x_0_cfg.ndim)), keepdim=True)
        x_0_rescaled = x_0_cfg * (std_pos / std_cfg)
        x_0 = guidance_rescale * x_0_rescaled + (1 - guidance_rescale) * x_0_cfg
        pred_v = self._xstart_to_pred(x_t, t, x_0)
        return pred_v

    @torch.no_grad()
    def sample_once(
            self,
            model,
            noise,
            x_t,
            t: float,
            t_prev: float,
            cond: Tensor | None = None,
            neg_cond: Tensor | None = None,
            sample_index: int = 0,
            guidance_strength: float = 3.0,
            guidance_interval: tuple[float, float] = (0.0, 1.0),
            guidance_rescale=0.0,
            multi_cond_method: MultiConditioningMethod | None = None,
            mask_strength: float | None = None,
            guidance_reward_scale: float | None = None,
            mask_interpolation: str = 'eci',
            mask_strength_sched_t_int: float = 0,
            mask_strength_sched_t_lin: bool = True,
            **kwargs
    ):
        """
        Sample x_{t-1} from the model using Euler method.

        Args:
            model: The model to sample from.
            x_t: The [N x C x ...] tensor of noisy inputs at time t.
            t: The current timestep.
            t_prev: The previous timestep.
            cond: conditional information.
            **kwargs: Additional arguments for model inference.

        Returns:
            a dict containing the following
            - 'pred_x_prev': x_{t-1}.
            - 'pred_x_0': a prediction of x_0.
        """

        ### Predict velocity based on condition(s)
        is_in_guidance_interval = guidance_interval[0] <= t <= guidance_interval[1]
        w = guidance_strength if is_in_guidance_interval else 1.0
        u = partial(super()._inference_model, model)

        if multi_cond_method in {'single_frontview', 'single_sideview'}:
            # if using single-image conditioning and multiple views are provided, remove the multiview dimension, taking only the appropriate viewpoint.
            if cond.ndim == 4:
                img_idx = 1 if multi_cond_method == 'single_frontview' else 0
                cond = cond[:, img_idx]
            v, v_cond, v_uncond = self.cfg_baseline(u, x_t, t, w, cond, neg_cond, **kwargs)
        elif multi_cond_method == 'guidance_alternating':
            v, v_cond, v_uncond = self.cfg_multicond_alternating(u, x_t, t, w, cond, neg_cond, sample_index, **kwargs)
        elif multi_cond_method == 'guidance_masked_avg':
            v, v_cond, v_uncond = self.cfg_multicond_masked_avg(u, x_t, t, w, cond, neg_cond, sample_index, **kwargs)
        elif multi_cond_method == 'guidance_additive':
            v, v_cond, v_uncond = self.cfg_multicond_additive(u, x_t, t, w, cond, neg_cond, sample_index, **kwargs)
        elif multi_cond_method == 'guidance_orthogonal':
            v, v_cond, v_uncond = self.cfg_multicond_orthogonal(u, x_t, t, w, cond, neg_cond, **kwargs)
        else:
            raise ValueError(f'Unknown multi_cond_method: {multi_cond_method}')

        ### Calculate projection to clean 'x_0', and projection to noise 'epsilon'
        pred_x_0, pred_eps = self._v_to_xstart_eps(x_t=x_t, t=t, v=v)

        ## Apply 'soft' gradient/reward guidance constraint
        if guidance_reward_scale is not None and guidance_reward_scale > 0.0 and 1.0 > t > 0.0:
            pred_x_0, v = self.mask_gradient_voxel_space(x_t, pred_x_0, t, v, guidance_reward_scale, **kwargs)
            # Recalculate projection to noise 'epsilon'
            pred_eps = self._xstart_to_eps(x_t, t, pred_x_0)

        ### Apply hard mask constraint
        if mask_strength is not None and mask_strength > 0.0 and 1.0 >= t > 0.0:
            mask_source = kwargs.get('mask_latent_source', 'mask')
            if mask_source == 'voxel':
                pred_x_0_masked, v_masked = self.mask_constraint_voxel_space(x_t, pred_x_0, t, v, **kwargs)
            elif mask_source in {'mask', 'empty'}:
                pred_x_0_masked, v_masked = self.mask_constraint_latent_space(x_t, pred_x_0, t, v, mask_source, **kwargs)
            else:
                raise ValueError(f'Unknown mask_source: {mask_source}')

            if mask_interpolation == 'eci':
                v_masked = self._x0_to_v_eci(pred_x_0_masked, noise, t)  # soft mask, should probably iterate a few times
            elif mask_interpolation == 'x_t':
                v_masked = self._xstart_to_pred(x_t, t, pred_x_0_masked)  # hard mask, may cause corruption
            else:
                raise ValueError(f'Unknown mask_interpolation: {mask_interpolation}')

            # Linear mix between masked and unmasked features
            sched_mask_strength = (mask_strength
                                   * (1.0 if t >= mask_strength_sched_t_int else 0.1)
                                   * (t if mask_strength_sched_t_lin else 1.0))
            v = (v_masked * sched_mask_strength) + (v * (1.0 - sched_mask_strength))
            # Recalculate projection to clean x0 and noise 'epsilon'
            pred_x_0, pred_eps = self._v_to_xstart_eps(x_t=x_t, t=t, v=v)

        ### Rescale velocity if requested
        if guidance_rescale > 0.0:
            v = self._rescale_cfg(v, v_cond, v_uncond, x_t, t, guidance_rescale)

        ### Euler ODE solver update step: x_{t-1} = x_t - v * dt
        dt = (t - t_prev)
        x_prev = x_t - dt * v

        return edict({"pred_x_prev": x_prev, "pred_x_0": pred_x_0, "pred_eps": pred_eps, "v": v})

    @torch.no_grad()
    def sample(
            self,
            model,
            noise,
            cond,
            neg_cond,
            steps: int = 12,
            rescale_t: float = 5.0,
            guidance_strength: float = 7.5,
            guidance_interval: tuple[float, float] = (0.6, 1.0),
            guidance_rescale=0.7,
            verbose: bool = True,
            tqdm_desc: str = "Sampling",
            **kwargs
    ):
        """
        Generate samples from the model using Euler method.

        Args:
            model: The model to sample from.
            noise: The initial noise tensor.
            cond: conditional information.
            neg_cond: negative conditional information.
            steps: The number of steps to sample.
            rescale_t: The rescale factor for t.
            guidance_strength: The strength of classifier-free guidance.
            guidance_interval: The interval for classifier-free guidance.
            verbose: If True, show a progress bar.
            **kwargs: Additional arguments for model_inference.

        Returns:
            a dict containing the following
            - 'samples': the model samples.
            - 'pred_x_t': a list of prediction of x_t.
            - 'pred_x_0': a list of prediction of x_0.
        """
        sample = noise
        t_seq = np.linspace(1, 0, steps + 1)
        t_seq = rescale_t * t_seq / (1 + (rescale_t - 1) * t_seq)
        t_seq = t_seq.tolist()
        t_pairs = list((t_seq[i], t_seq[i + 1]) for i in range(steps))
        ret = edict({"samples": None, "pred_x_t": [], "pred_x_0": [], "v": [], "t": [], "samples_t": []})
        i = 0
        for t, t_prev in tqdm(t_pairs, desc=tqdm_desc, disable=not verbose):
            out = self.sample_once(model, noise, sample, t, t_prev, cond, neg_cond, i, guidance_strength, guidance_interval, guidance_rescale, **kwargs)
            sample = out.pred_x_prev
            ret.pred_x_t.append(out.pred_x_prev)
            ret.pred_x_0.append(out.pred_x_0)
            ret.v.append(out.v)
            ret.t.append(t)
            ret.samples_t.append(sample)
            i = i + 1
        ret.t.append(t_prev)
        ret.samples = sample
        return ret
