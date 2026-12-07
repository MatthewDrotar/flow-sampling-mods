import copy
import json
import math
from typing import Any

import einops as ops
import numpy as np
import torch
from easydict import EasyDict
from huggingface_hub import hf_hub_download
from PIL import Image
from torch import nn
from trellis2 import models
from trellis2.models.sc_vaes.fdg_vae import FlexiDualGridVaeDecoder
from trellis2.models.sparse_structure_flow import SparseStructureFlowModel
from trellis2.models.sparse_structure_vae import (
    SparseStructureDecoder,
    SparseStructureEncoder,
)
from trellis2.models.structured_latent_flow import SLatFlowModel
from trellis2.modules.image_feature_extractor import DinoV3FeatureExtractor
from trellis2.modules.sparse.basic import SparseTensor
from trellis2.pipelines.base import Pipeline
from trellis2.pipelines.rembg import BiRefNet
from trellis2.pipelines.samplers import (
    FlowEulerGuidanceIntervalSampler,
    FlowEulerSampler,
)
from trellis2.representations.mesh import Mesh, MeshWithVoxel

from sampling_mod.experiment_types import (
    ExperimentInputs,
)
from sampling_mod.my_ss_sampler import MySSFlowEulerCfgSampler
from sampling_mod.utils import utils


def load_image_condition_model() -> DinoV3FeatureExtractor:
    image_cond_model = DinoV3FeatureExtractor(model_name='facebook/dinov3-vitl16-pretrain-lvd1689m')
    return image_cond_model


def load_pipeline_config() -> dict:
    config_file = hf_hub_download("microsoft/TRELLIS.2-4B", "pipeline.json")
    with open(config_file, 'r') as f:
        pipeline_config = json.load(f)
        return pipeline_config


def load_rembg_model() -> BiRefNet:
    rembg_model = BiRefNet(model_name='briaai/RMBG-2.0')
    return rembg_model


def load_ss_flow_model() -> SparseStructureFlowModel:
    denoiser_model = models.from_pretrained('microsoft/TRELLIS.2-4B/ckpts/ss_flow_img_dit_1_3B_64_bf16')
    denoiser_model.eval()
    denoiser_model.requires_grad_(False)
    return denoiser_model


def load_ss_sampler() -> FlowEulerSampler:
    return FlowEulerGuidanceIntervalSampler(sigma_min=1e-05)


def load_my_ss_sampler() -> MySSFlowEulerCfgSampler:
    return MySSFlowEulerCfgSampler(sigma_min=1e-05)


def load_ss_decoder_model() -> SparseStructureDecoder:
    decoder_model = models.from_pretrained('microsoft/TRELLIS-image-large/ckpts/ss_dec_conv3d_16l8_fp16')
    decoder_model.eval()
    decoder_model.requires_grad_(False)
    return decoder_model


def load_ss_encoder_model() -> SparseStructureEncoder:
    encoder_model = models.from_pretrained('microsoft/TRELLIS-image-large/ckpts/ss_enc_conv3d_16l8_fp16')
    encoder_model.eval()
    encoder_model.requires_grad_(False)
    return encoder_model


def load_shape_slat_flow_model_512() -> SLatFlowModel:
    model_file = load_pipeline_config()['args']['models']['shape_slat_flow_model_512']
    slat_flow_model = models.from_pretrained(f'microsoft/TRELLIS.2-4B/{model_file}')
    slat_flow_model.eval()
    slat_flow_model.requires_grad_(False)
    return slat_flow_model


def load_shape_slat_flow_model_1024() -> SLatFlowModel:
    model_file = load_pipeline_config()['args']['models']['shape_slat_flow_model_1024']
    slat_flow_model = models.from_pretrained(f'microsoft/TRELLIS.2-4B/{model_file}')
    slat_flow_model.eval()
    slat_flow_model.requires_grad_(False)
    return slat_flow_model


def load_shape_slat_sampler() -> FlowEulerGuidanceIntervalSampler:
    return FlowEulerGuidanceIntervalSampler(sigma_min=1e-05)


def load_tex_slat_sampler() -> FlowEulerGuidanceIntervalSampler:
    return FlowEulerGuidanceIntervalSampler(sigma_min=1e-05)


def load_shape_slat_decoder() -> FlexiDualGridVaeDecoder:
    model_file = load_pipeline_config()['args']['models']['shape_slat_decoder']
    shape_slat_decoder = models.from_pretrained(f'microsoft/TRELLIS.2-4B/{model_file}')
    shape_slat_decoder.eval()
    shape_slat_decoder.requires_grad_(False)
    return shape_slat_decoder


def load_tex_slat_flow_model_512() -> SLatFlowModel:
    model_file = load_pipeline_config()['args']['models']['tex_slat_flow_model_512']
    slat_flow_model = models.from_pretrained(f'microsoft/TRELLIS.2-4B/{model_file}')
    slat_flow_model.eval()
    slat_flow_model.requires_grad_(False)
    return slat_flow_model


def load_tex_slat_flow_model_1024() -> SLatFlowModel:
    model_file = load_pipeline_config()['args']['models']['tex_slat_flow_model_1024']
    slat_flow_model = models.from_pretrained(f'microsoft/TRELLIS.2-4B/{model_file}')
    slat_flow_model.eval()
    slat_flow_model.requires_grad_(False)
    return slat_flow_model


def load_tex_slat_decoder() -> FlexiDualGridVaeDecoder:
    model_file = load_pipeline_config()['args']['models']['tex_slat_decoder']
    tex_slat_decoder = models.from_pretrained(f'microsoft/TRELLIS.2-4B/{model_file}')
    tex_slat_decoder.eval()
    tex_slat_decoder.requires_grad_(False)
    return tex_slat_decoder


def load_base_pipeline() -> Any:  # Pipeline:
    pipeline = Pipeline.from_pretrained("microsoft/TRELLIS.2-4B")
    return pipeline


def load_my_pipeline() -> Any:  # MyTrellis2ImageTo3DPipeline:
    from sampling_mod.my_pipeline import MyTrellis2ImageTo3DPipeline  # local import: avoids circular import
    pipeline: MyTrellis2ImageTo3DPipeline = MyTrellis2ImageTo3DPipeline.from_baseline()
    return pipeline


def load_images_batched(batch_inputs: list[ExperimentInputs]) -> list[list[Image.Image]]:
    images_batched: list[list[Image.Image]] = []
    for inputs in batch_inputs:
        multi_cond_image_paths = inputs.get_all_img_paths()
        input_image_list = [Image.open(p) for p in multi_cond_image_paths]
        images_batched.append(input_image_list)
    return images_batched


def preprocess_images_batched(inputs: list[list[Image.Image]], rembg_model, low_vram: bool, include_alpha_channel: bool,
                              center_crop: bool, common_crop: bool, alpha_thresh: float, smallest_crop=0.5) -> list[list[Image.Image]]:
    outputs: list[list[Image.Image]] = []
    for img in inputs:
        output = preprocess_images(img, rembg_model, low_vram, include_alpha_channel, center_crop, common_crop, alpha_thresh, smallest_crop)
        outputs.append(output)
    return outputs


def preprocess_images(inputs: list[Image.Image], rembg_model, low_vram: bool, include_alpha_channel: bool,
                      center_crop: bool, common_crop: bool, alpha_thresh: float, smallest_crop=0.5) -> list[Image.Image]:
    """
    Preprocess the input image.
    """
    outputs_boxed: list[tuple[int, int, int, int]] = []
    for img in inputs:
        # if has alpha channel, use it directly; otherwise, remove background
        has_alpha = False
        if img.mode == 'RGBA':
            alpha = np.array(img)[:, :, 3]
            if not np.all(alpha == 255):
                has_alpha = True
        if has_alpha:
            # premultiply the alpha so that resizing the image doesn't cause black artifacts
            img = img.convert("RGBa")
        max_size = max(img.size)
        scale = min(1, 1024 / max_size)
        if scale < 1:
            img = img.resize((int(img.width * scale), int(img.height * scale)), Image.Resampling.LANCZOS)
        if has_alpha:
            output = img
        else:
            img = img.convert('RGB')
            if low_vram:
                rembg_model.to('cuda')
            output = rembg_model(img)
            if low_vram:
                rembg_model.cpu()
        output_np = np.array(output)
        alpha = output_np[:, :, 3]
        bbox = np.argwhere(alpha > alpha_thresh * 255)
        bbox = np.min(bbox[:, 1]), np.min(bbox[:, 0]), np.max(bbox[:, 1]), np.max(bbox[:, 0])
        if center_crop:
            xmin, xmax = bbox[0], bbox[2]
            ymin, ymax = bbox[1], bbox[3]
            center = (output_np.shape[0] / 2, output_np.shape[1] / 2)
            size = max(abs(xmax - center[0]), abs(center[0] - xmin), abs(ymax - center[1]), abs(center[1] - ymin)) * 2
            size = max(size, max(img.size) * smallest_crop)  # don't crop any smaller than ~half the image size, otherwise the size difference between the viewpoints is too skewed.
            size = math.ceil(size)
            extent = math.ceil(size / 2)
            bbox = center[0] - extent, center[1] - extent, center[0] + extent, center[1] + extent
        else:
            xmin, xmax = bbox[0], bbox[2]
            ymin, ymax = bbox[1], bbox[3]
            center = (xmin + xmax) / 2, (ymin + ymax) / 2
            size = max(xmax - xmin, ymax - ymin)  # want a square crop so take the longest edge of the alpha crop
            size = max(size, max(img.size) * smallest_crop)  # don't crop any smaller than ~half the image size, otherwise the size difference between the viewpoints is too skewed.
            size = math.ceil(size)
            extent = math.ceil(size / 2)
            bbox = center[0] - extent, center[1] - extent, center[0] + extent, center[1] + extent
        outputs_boxed.append((output, bbox))

    # find a common extended bounding box to crop to (ie, union the bounding boxes)
    xmin = min([bbox[0] for (output, bbox) in outputs_boxed])
    xmax = max([bbox[2] for (output, bbox) in outputs_boxed])
    ymin = min([bbox[1] for (output, bbox) in outputs_boxed])
    ymax = max([bbox[3] for (output, bbox) in outputs_boxed])
    # we want a square crop so extend the shorter edge from center
    center = ((xmax - xmin) / 2 + xmin, (ymax - ymin) / 2 + ymin)
    size = int(max(xmax - xmin, ymax - ymin))
    extent = math.ceil(size / 2)
    bbox = center[0] - extent, center[1] - extent, center[0] + extent, center[1] + extent
    # bbox = (xmin, ymin, xmax, ymax)  # --> this is for a tighter unsquare bbox

    # crop all images to the same bounding box
    outputs: list[Image.Image] = []
    for i, output_boxed in enumerate(outputs_boxed):
        img, img_bbox = output_boxed
        if common_crop:
            output: Image.Image = img.crop(bbox)
        else:
            # crop needs to be square
            output: Image.Image = img.crop(img_bbox)
        assert output.width == output.height, "Image crop was not square"
        if not include_alpha_channel:
            output = output.convert("RGB")
        outputs.append(output)

    return outputs


def get_batched_multiview_mask(images: list[list[Image.Image]], grid_dim: int, device: torch.device, mask_threshold: float):
    batch_size = len(images)
    img_count = len(images[0])
    merged_mask = torch.ones([batch_size, grid_dim, grid_dim, grid_dim], device=device)
    for b in range(batch_size):
        for i in range(img_count):
            alpha_mask = utils.get_mask_grid(images[b][i], grid_dim, 'right_side' if i == 0 else 'front', mask_threshold=mask_threshold).to(device=device)
            merged_mask[b] = merged_mask[b] * alpha_mask
        merged_mask[b] = (merged_mask[b] > mask_threshold).float()
    return merged_mask


def get_multi_cond(image_cond_model: DinoV3FeatureExtractor, ss_encoder_model,
                   images: list[list[Image.Image]], resolution: int,
                   include_neg_cond: bool, include_mask: bool, mask_maxpool_res: int,
                   input_center_crop: bool, input_common_crop: bool, input_alpha_thresh: float,
                   mask_center_crop: bool, mask_common_crop: bool, mask_alpha_thresh: float,
                   ):
    result = {}
    # result['multi_cond_method'] = multi_cond_method
    image_cond_model.image_size = resolution
    prev_device = image_cond_model.model.device
    target_device = images.device if isinstance(images, torch.Tensor) else torch.device('cuda')

    if isinstance(images, list):
        images_for_cond = preprocess_images_batched(inputs=images, rembg_model=None, low_vram=False, include_alpha_channel=False,
                                                    center_crop=input_center_crop, common_crop=input_common_crop, alpha_thresh=input_alpha_thresh)
    else:
        print("WARNING: get_multi_cond() images is not a list, assuming it's already preprocessed")
        images_for_cond = images

    batch_size = len(images_for_cond)
    img_count = len(images_for_cond[0])
    assert all(len(i) == img_count for i in images_for_cond), f"Each batch must have the same number of conditioning images ({img_count})."
    images_flattened = [img for batch_images in images_for_cond for img in batch_images]

    image_cond_model.to(target_device)
    cond_flattened = image_cond_model(images_flattened)
    image_cond_model.to(device=prev_device)

    # add dimension for multiple images per batch
    cond = ops.rearrange(cond_flattened, '(b v) f hw -> b v f hw', b=batch_size, v=img_count)

    result['cond'] = cond
    if include_neg_cond:
        # want [b f hw]
        result['neg_cond'] = torch.zeros_like(cond[0:1, 0:1].squeeze(0).expand(batch_size, -1, -1), device=cond.device)

    if include_mask:
        if isinstance(images, list):
            images_for_mask = preprocess_images_batched(inputs=images, rembg_model=None, low_vram=False, include_alpha_channel=True,
                                                        center_crop=mask_center_crop, common_crop=mask_common_crop, alpha_thresh=mask_alpha_thresh)
        else:
            print("WARNING: get_multi_cond() images is not a list, assuming it's already preprocessed")
            images_for_mask = images
        if mask_maxpool_res > 0:
            assert mask_maxpool_res & (mask_maxpool_res - 1) == 0, "mask_maxpool_res must be a power of 2"
            # start at a resolution of 128 and downscale using max pool to make sure thing geometry doesn't get cut out (ie rounded down) during downscaling
            mask_maxpooled = get_batched_multiview_mask(images_for_mask, grid_dim=mask_maxpool_res, device=cond.device, mask_threshold=mask_alpha_thresh)  # [B, 128, 128, 128]
            result['cond_mask_64'] = torch.nn.functional.max_pool3d(mask_maxpooled, kernel_size=(mask_maxpool_res // 64), stride=(mask_maxpool_res // 64),
                                                                    padding=0)  # [B, 64, 64, 64]
            result['cond_mask_32'] = torch.nn.functional.max_pool3d(mask_maxpooled, kernel_size=(mask_maxpool_res // 32), stride=(mask_maxpool_res // 32),
                                                                    padding=0)  # [B, 32, 32, 32]
            result['cond_mask_16'] = torch.nn.functional.max_pool3d(mask_maxpooled, kernel_size=(mask_maxpool_res // 16), stride=(mask_maxpool_res // 16),
                                                                    padding=0)  # [B, 16, 16, 16]
        else:
            # if mask_maxpool_res == 0, don't use maxpool for downscaling, just downscale from the original image.
            result['cond_mask_64'] = get_batched_multiview_mask(images_for_mask, grid_dim=64, device=cond.device, mask_threshold=mask_alpha_thresh)  # [B, 64, 64, 64]
            result['cond_mask_32'] = get_batched_multiview_mask(images_for_mask, grid_dim=32, device=cond.device, mask_threshold=mask_alpha_thresh)  # [B, 32, 32, 32]
            result['cond_mask_16'] = get_batched_multiview_mask(images_for_mask, grid_dim=16, device=cond.device, mask_threshold=mask_alpha_thresh)  # [B, 16, 16, 16]

        # also add the latent encoded conditional
        if ss_encoder_model is not None:
            with torch.no_grad():
                merged_mask_64 = result['cond_mask_64'].unsqueeze(1)  # add feature dim to make it work with ss_encoder

                prev_device = ss_encoder_model.device
                ss_encoder_model.to(device=cond.device)
                empty_grid_latent = ss_encoder_model(torch.zeros([1, 1, 64, 64, 64], device=cond.device))
                cond_mask_latent = ss_encoder_model(merged_mask_64, sample_posterior=False)
                ss_encoder_model.to(device=prev_device)

                result['cond_mask_latent'] = cond_mask_latent
                result['empty_grid_latent'] = empty_grid_latent

    return result


def run_mask_orientation_sampling(
        ss_flow_model: SparseStructureFlowModel,
        ss_decoder_model: SparseStructureDecoder,
        ss_encoder_model: SparseStructureEncoder,
        ss_sampler: FlowEulerSampler,
        cond: dict,
        resolution: int,
        num_samples: int = 1,
        ss_sampler_params: dict | None = None,
        seed: int = -1,
        device: torch.device | None = None,
) -> tuple[int, int, int]:
    """
    Replaces the cond['cond_mask_{resolution}'] grids with re-oriented ones
    Returns: list of (yaw_k, pitch_k, roll_k) tuples for each batch item.
     """
    if ss_sampler_params is None:
        ss_sampler_params = {}
    orient_sampler_params = copy.deepcopy(ss_sampler_params)
    orient_sampler_params['steps'] = 6
    orient_sampler_params['mask_strength'] = 0.0
    orient_sampler_params['guidance_reward_scale'] = 0.0

    # Run sampling on baseline
    pred_orient_coords, _ = sample_sparse_structure(
        ss_flow_model,
        ss_decoder_model,
        ss_encoder_model,
        ss_sampler,
        cond,
        resolution,
        num_samples=num_samples,
        sampler_params=orient_sampler_params,
        seed=seed,
        device=device,
        return_debug_info=False)

    applied_rotations: list[tuple[int, int, int]] = []
    if pred_orient_coords.shape[0] > 0:
        pred_orient_grids = utils.coords_to_occupancy_grid(pred_orient_coords, resolution)

        # For each batch item, find the best fit orientation
        mask_key = f'cond_mask_{resolution}'  # use the same grid size as the predicted occupancy grid
        batch_size = len(pred_orient_grids)
        assert len(cond[mask_key]) == batch_size, f"Expected {batch_size} masks but got {len(cond[mask_key])}"
        for b in range(batch_size):
            (yaw_k, pitch_k, roll_k), _ = utils.find_best_fit_orientation(cond[mask_key][b].cuda(), pred_orient_grids[b], turntable_only=True)
            applied_rotations.append((yaw_k, pitch_k, roll_k))
            # rotate this batch's view grids in the cond[]
            if yaw_k != 0 or pitch_k != 0 or roll_k != 0:
                rotate_cond_masks_in_place(cond, b, yaw_k, pitch_k, roll_k)
    else:
        print("run_mask_orientation_sampling(): No coords predicted. Skipping mask re-orientation.")
        pred_orient_grids = None
    return applied_rotations, pred_orient_grids


def rotate_cond_masks_in_place(cond: dict, b: int, yaw_k: int, pitch_k: int, roll_k: int):
    # replace the cond mask with the rotated one
    for mk in ['cond_mask_16', 'cond_mask_32', 'cond_mask_64']:
        cond[mk][b] = utils.rotate_grid(yaw_k, pitch_k, roll_k, cond[mk][b])
    # latent space has an extra feature dimension so rotate those over different dimensions
    for mk in ['cond_mask_latent', 'empty_grid_latent']:
        if mk in cond and len(cond[mk]) > b:
            cond[mk][b] = utils.rotate_latent(yaw_k, pitch_k, roll_k, cond[mk][b])


def sample_sparse_structure(
        flow_model: SparseStructureFlowModel,
        ss_decoder_model: SparseStructureDecoder,
        ss_encoder_model: SparseStructureEncoder,
        ss_sampler: FlowEulerSampler,
        cond: dict,
        resolution: int,
        num_samples: int = 1,
        sampler_params: dict | None = None,
        seed: int = -1,
        device: torch.device | None = None,
        return_debug_info: bool = False
) -> tuple[torch.Tensor, dict]:
    """
    Sample sparse structures with the given conditioning.

    Args:
        cond (dict): The conditioning information.
        resolution (int): The resolution of the sparse structure.
        num_samples (int): The number of samples to generate.
        sampler_params (dict): Additional parameters for the sampler.

    Returns:
        torch.Tensor | tuple[torch.Tensor, dict]:
    """
    # Sample sparse structure latent
    if sampler_params is None:
        sampler_params = {}
    if seed != -1:
        torch.manual_seed(seed)
    reso = flow_model.resolution
    in_channels = flow_model.in_channels
    if device is not None:
        model_device = device
    else:
        model_device = flow_model.device

    noise = torch.randn(num_samples, in_channels, reso, reso, reso).to(model_device)
    sampler_params = {**sampler_params}
    sampling_details = ss_sampler.sample(
        flow_model,
        noise,
        **cond,
        **sampler_params,
        verbose=True,
        tqdm_desc="Sampling sparse structure",
        decoder_model=ss_decoder_model,
        encoder_model=ss_encoder_model,
        pipeline_stage='sparse_structure'
    )
    z_s = sampling_details.samples

    # Decode sparse structure latent
    decoded_grid = ss_decoder_model(z_s)
    occupancy_grid = decoded_grid > 0

    if resolution != occupancy_grid.shape[2]:
        ratio = occupancy_grid.shape[2] // resolution
        occupancy_grid = torch.nn.functional.max_pool3d(occupancy_grid.float(), ratio, ratio, 0) > 0.5
        decoded_grid = torch.nn.functional.max_pool3d(decoded_grid, ratio, ratio, 0)
    coords = torch.argwhere(occupancy_grid)[:, [0, 2, 3, 4]].int()

    debug_return = {}
    if return_debug_info:
        # Visualize the sampled sparse structure latent. See SparseStructureLatentVisMixin.visualize_sample()
        z_0 = torch.stack(sampling_details.pred_x_0, dim=1).cuda()
        step_count = len(sampling_details.pred_x_0)
        z_0 = ops.rearrange(z_0, "b v c x y z -> (b v) c x y z")
        ss_t = ss_decoder_model(z_0)
        debug_return['ss_t'] = ops.rearrange(ss_t, "(b v) c x y z -> b v c x y z", v=step_count).detach().cpu()
        debug_return['decoded_grid'] = decoded_grid.cpu()
        debug_return['z_t'] = [noise] + sampling_details.pred_x_t
        debug_return['flow_field_over_time'] = sampling_details.v
        debug_return['t'] = sampling_details.t
        debug_return['decoded_v'] = torch.func.jvp(ss_decoder_model, (torch.concat(sampling_details.samples_t, dim=0),), (torch.concat(sampling_details.v, dim=0),))
        del z_0

    return coords, debug_return


def sparse_struct_to_shape_mesh(
        cond: dict,
        slat_flow_model: SLatFlowModel,
        shape_slat_decoder: FlexiDualGridVaeDecoder,
        slat_decoder_resolution: int,
        sparse_coords: torch.Tensor,
        sampler_params: dict,
        shape_slat_sampler: FlowEulerSampler,
        shape_slat_normalization: dict,
) -> tuple[list[Mesh], list[SparseTensor], EasyDict]:
    # Sample structured latent
    device = sparse_coords.device

    noise = SparseTensor(
        feats=torch.randn(sparse_coords.shape[0], slat_flow_model.in_channels).to(device),
        coords=sparse_coords,
    )

    prev_device = slat_flow_model.device
    slat_flow_model.to(device)
    sampling_details = shape_slat_sampler.sample(
        slat_flow_model,
        noise,
        **cond,
        **sampler_params,
        verbose=True,
        tqdm_desc="Sampling shape SLat",
        pipeline_stage='shape_slat'
    )
    slat = sampling_details.samples
    slat_flow_model.to(prev_device)

    std = torch.tensor(shape_slat_normalization['std'])[None].to(slat.device)
    mean = torch.tensor(shape_slat_normalization['mean'])[None].to(slat.device)
    slat = slat * std + mean

    # Decode slat into shape
    shape_slat_decoder.set_resolution(slat_decoder_resolution)
    prev_device = shape_slat_decoder.device
    shape_slat_decoder.to(device)
    meshes, subs = shape_slat_decoder(slat, return_subs=True)
    shape_slat_decoder.to(prev_device)

    return meshes, subs, sampling_details


def shape_mesh_to_pbr_mesh(
        cond: dict,
        tex_flow_model: SLatFlowModel,
        tex_slat_decoder: FlexiDualGridVaeDecoder,
        shape_slat: SparseTensor,
        shape_meshes: list[Mesh],
        shape_subs: list[SparseTensor],
        sampler_params: dict,
        tex_slat_sampler: FlowEulerSampler,
        tex_slat_normalization: dict,
        shape_resolution: int,
) -> tuple[list[MeshWithVoxel], EasyDict]:
    """
    shape_slat must be the normalized shape SLat as output by the shape sampler
    (i.e. sampling_details.samples from sparse_struct_to_shape_mesh()), which is what the texture flow model expects as concat_cond.
    """
    device = shape_slat.device

    in_channels = tex_flow_model.in_channels if isinstance(tex_flow_model, nn.Module) else tex_flow_model[0].in_channels
    noise = shape_slat.replace(feats=torch.randn(shape_slat.coords.shape[0], in_channels - shape_slat.feats.shape[1]).to(device))

    prev_device = tex_flow_model.device
    tex_flow_model.to(device)
    sampling_details = tex_slat_sampler.sample(
        tex_flow_model,
        noise,
        concat_cond=shape_slat,
        **cond,
        **sampler_params,
        verbose=True,
        tqdm_desc="Sampling texture SLat",
        pipeline_stage='texture_slat'
    )
    tex_slat = sampling_details.samples
    tex_flow_model.to(prev_device)

    std = torch.tensor(tex_slat_normalization['std'])[None].to(tex_slat.device)
    mean = torch.tensor(tex_slat_normalization['mean'])[None].to(tex_slat.device)
    tex_slat = tex_slat * std + mean

    # Decode slat into pbr mesh
    prev_device = tex_slat_decoder.device
    tex_slat_decoder.to(device)
    tex_voxels = tex_slat_decoder(tex_slat, guide_subs=shape_subs) * 0.5 + 0.5
    tex_slat_decoder.to(prev_device)

    pbr_attr_layout = {
        'base_color': slice(0, 3),
        'metallic': slice(3, 4),
        'roughness': slice(4, 5),
        'alpha': slice(5, 6),
    }
    out_mesh = []
    for m, v in zip(shape_meshes, tex_voxels):
        m.fill_holes()
        out_mesh.append(
            MeshWithVoxel(
                m.vertices, m.faces,
                origin=[-0.5, -0.5, -0.5],
                voxel_size=1 / shape_resolution,
                coords=v.coords[:, 1:],
                attrs=v.feats,
                voxel_shape=torch.Size([*v.shape, *v.spatial_shape]),
                layout=pbr_attr_layout
            )
        )

    sampling_details.coords = tex_voxels.coords

    return out_mesh, sampling_details
