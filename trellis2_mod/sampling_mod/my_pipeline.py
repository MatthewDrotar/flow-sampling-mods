from functools import cached_property
from typing import Any

import torch
from PIL import Image
from torch import Tensor, nn
from trellis2.models.sc_vaes.fdg_vae import FlexiDualGridVaeDecoder
from trellis2.models.sparse_structure_flow import SparseStructureFlowModel
from trellis2.models.sparse_structure_vae import (
    SparseStructureDecoder,
    SparseStructureEncoder,
)
from trellis2.models.structured_latent_flow import SLatFlowModel
from trellis2.modules.image_feature_extractor import DinoV3FeatureExtractor
from trellis2.modules.sparse import SparseTensor
from trellis2.pipelines import samplers
from trellis2.pipelines.base import Pipeline
from trellis2.pipelines.rembg import BiRefNet
from trellis2.representations import Mesh, MeshWithVoxel
from sampling_mod.experiment_types import ExperimentOptions
from sampling_mod.my_ss_sampler import MySSFlowEulerCfgSampler
from sampling_mod.utils import pipeline_utils

default_mask_maxpool_res = 128
default_mask_center_crop = True
default_mask_common_crop = True
default_mask_alpha_thresh = 0.5
default_input_center_crop = True
default_input_common_crop = True
default_input_alpha_thresh = 0.5
default_seed = 9001


class MyTrellis2ImageTo3DPipeline(Pipeline):
    """
    Modified Pipeline for inferring Trellis2 image-to-3D models.

    Args:
        sparse_structure_sampler (samplers.Sampler): The sampler for the sparse structure.
        shape_slat_sampler (samplers.Sampler): The sampler for the structured latent.
        tex_slat_sampler (samplers.Sampler): The sampler for the texture latent.
        sparse_structure_sampler_params (dict): The parameters for the sparse structure sampler.
        shape_slat_sampler_params (dict): The parameters for the structured latent sampler.
        tex_slat_sampler_params (dict): The parameters for the texture latent sampler.
        shape_slat_normalization (dict): The normalization parameters for the structured latent.
        tex_slat_normalization (dict): The normalization parameters for the texture latent.
        low_vram (bool): Whether to use low-VRAM mode.
    """

    def __init__(
            self,
            sparse_structure_sampler: MySSFlowEulerCfgSampler,
            shape_slat_sampler: samplers.FlowEulerSampler,
            tex_slat_sampler: samplers.FlowEulerGuidanceIntervalSampler,
            sparse_structure_sampler_params: dict,
            shape_slat_sampler_params: dict,
            tex_slat_sampler_params: dict,
            shape_slat_normalization: dict,
            tex_slat_normalization: dict,
            low_vram: bool = True,
            default_pipeline_type: str = '1024_cascade',
    ):
        super().__init__(models={})
        self.sparse_structure_sampler: MySSFlowEulerCfgSampler = sparse_structure_sampler
        self.shape_slat_sampler: samplers.FlowEulerSampler = shape_slat_sampler
        self.tex_slat_sampler: samplers.FlowEulerGuidanceIntervalSampler = tex_slat_sampler
        self.sparse_structure_sampler_params = sparse_structure_sampler_params
        self.shape_slat_sampler_params = shape_slat_sampler_params
        self.tex_slat_sampler_params = tex_slat_sampler_params
        self.shape_slat_normalization = shape_slat_normalization
        self.tex_slat_normalization = tex_slat_normalization

        self.low_vram = low_vram
        self.default_pipeline_type = default_pipeline_type
        self.pbr_attr_layout = {
            'base_color': slice(0, 3),
            'metallic': slice(3, 4),
            'roughness': slice(4, 5),
            'alpha': slice(5, 6),
        }
        self._device = 'cuda'
        self.config_json = ''

    @classmethod
    def from_baseline(cls) -> "MyTrellis2ImageTo3DPipeline":
        """
        Load baseline pretrained model.
        """

        pipeline_config = pipeline_utils.load_pipeline_config()
        args = pipeline_config['args']

        pipeline = MyTrellis2ImageTo3DPipeline(
            sparse_structure_sampler=MySSFlowEulerCfgSampler(**args['sparse_structure_sampler']['args']),
            sparse_structure_sampler_params=args['sparse_structure_sampler']['params'],
            # shape_slat_sampler=MyShapeFlowEulerCfgSampler(**args['shape_slat_sampler']['args']),   # NOTE: For future work on modifying the detailed shape sampler
            shape_slat_sampler=getattr(samplers, args['shape_slat_sampler']['name'])(**args['shape_slat_sampler']['args']),
            shape_slat_sampler_params=args['shape_slat_sampler']['params'],
            tex_slat_sampler=getattr(samplers, args['tex_slat_sampler']['name'])(**args['tex_slat_sampler']['args']),
            tex_slat_sampler_params=args['tex_slat_sampler']['params'],
            shape_slat_normalization=args['shape_slat_normalization'],
            tex_slat_normalization=args['tex_slat_normalization'],
            low_vram=False,
            default_pipeline_type='512',
        )
        pipeline.config_json = pipeline_config
        pipeline.cuda()
        return pipeline

    model_names_to_load = []  # Don't preload any modules. All will be lazy loaded.

    @cached_property
    def image_cond_model(self) -> DinoV3FeatureExtractor:
        m = pipeline_utils.load_image_condition_model()
        m.cuda()
        return m

    @cached_property
    def rembg_model(self) -> BiRefNet:
        return pipeline_utils.load_rembg_model().cuda()

    @cached_property
    def sparse_structure_flow_model(self) -> SparseStructureFlowModel:
        return pipeline_utils.load_ss_flow_model().cuda()

    @cached_property
    def sparse_structure_encoder(self) -> SparseStructureEncoder:
        return pipeline_utils.load_ss_encoder_model().cuda()

    @cached_property
    def sparse_structure_decoder(self) -> SparseStructureDecoder:
        return pipeline_utils.load_ss_decoder_model().cuda()

    @cached_property
    def shape_slat_flow_model_512(self) -> SLatFlowModel:
        return pipeline_utils.load_shape_slat_flow_model_512().cuda()

    @cached_property
    def shape_slat_flow_model_1024(self) -> SLatFlowModel:
        return pipeline_utils.load_shape_slat_flow_model_1024().cuda()

    @cached_property
    def shape_slat_decoder(self) -> FlexiDualGridVaeDecoder:
        return pipeline_utils.load_shape_slat_decoder().cuda()

    @cached_property
    def tex_slat_decoder(self) -> FlexiDualGridVaeDecoder:
        return pipeline_utils.load_tex_slat_decoder().cuda()

    @cached_property
    def tex_slat_flow_model_512(self) -> SLatFlowModel:
        return pipeline_utils.load_tex_slat_flow_model_512().cuda()

    @cached_property
    def tex_slat_flow_model_1024(self) -> SLatFlowModel:
        return pipeline_utils.load_tex_slat_flow_model_1024().cuda()

    def preload_all_models(self):
        print("Preloading all models...")
        _ = self.image_cond_model
        _ = self.sparse_structure_flow_model
        _ = self.sparse_structure_encoder
        _ = self.sparse_structure_decoder
        _ = self.shape_slat_flow_model_512
        _ = self.shape_slat_flow_model_1024
        _ = self.shape_slat_decoder
        _ = self.tex_slat_decoder
        _ = self.tex_slat_flow_model_512
        _ = self.tex_slat_flow_model_1024
        print("... done preloading all models")

    def to(self, device: torch.device) -> None:
        self._device = device
        if not self.low_vram:
            super().to(device)
            self.image_cond_model.to(device)
            if self.rembg_model is not None:
                self.rembg_model.to(device)

    def get_multi_cond(self,
                       images: list[list[Image.Image]], resolution: int,
                       include_neg_cond: bool, include_mask: bool, mask_maxpool_res: int,
                       input_center_crop: bool, input_common_crop: bool, input_alpha_thresh: float,
                       mask_center_crop: bool, mask_common_crop: bool, mask_alpha_thresh: float):
        return pipeline_utils.get_multi_cond(
            self.image_cond_model, self.sparse_structure_encoder,
            images, resolution,
            include_neg_cond=include_neg_cond, include_mask=include_mask, mask_maxpool_res=mask_maxpool_res,
            input_center_crop=input_center_crop, input_common_crop=input_common_crop, input_alpha_thresh=input_alpha_thresh,
            mask_center_crop=mask_center_crop, mask_common_crop=mask_common_crop, mask_alpha_thresh=mask_alpha_thresh,
        )

    def get_multi_cond_defaults(self, images: list[list[Image.Image]]):
        return self.get_multi_cond(
            images, resolution=512, include_neg_cond=True, include_mask=True, mask_maxpool_res=default_mask_maxpool_res,
            input_center_crop=default_input_center_crop, input_common_crop=default_input_common_crop, input_alpha_thresh=default_input_alpha_thresh,
            mask_center_crop=default_mask_center_crop, mask_common_crop=default_mask_common_crop, mask_alpha_thresh=default_mask_alpha_thresh)

    def sample_sparse_structure(
            self,
            cond: dict,
            resolution: int,
            num_samples: int = 1,
            sampler_params=None,
            seed: int = -1,
            return_debug_info: bool = False,
    ) -> tuple[torch.Tensor, dict]:
        # combine default sampler params with overrides from this call
        if sampler_params is None:
            sampler_params = {}
        sampler_params = {**self.sparse_structure_sampler_params, **sampler_params}

        return pipeline_utils.sample_sparse_structure(
            self.sparse_structure_flow_model,
            self.sparse_structure_decoder,
            self.sparse_structure_encoder,
            self.sparse_structure_sampler,
            cond,
            resolution,
            num_samples,
            sampler_params,
            seed=seed,
            device=self.device,
            return_debug_info=return_debug_info,
        )

    def sample_shape_slat(
            self,
            cond: dict,
            flow_model,
            coords: torch.Tensor,
            sampler_params: dict = None,
    ) -> SparseTensor:
        """
        Sample structured latent with the given conditioning.

        Args:
            cond (dict): The conditioning information.
            coords (torch.Tensor): The coordinates of the sparse structure.
            sampler_params (dict): Additional parameters for the sampler.
        """
        # Sample structured latent
        if sampler_params is None:
            sampler_params = {}
        noise = SparseTensor(
            feats=torch.randn(coords.shape[0], flow_model.in_channels).to(self.device),
            coords=coords,
        )
        sampler_params = {**self.shape_slat_sampler_params, **sampler_params}
        if self.low_vram:
            flow_model.to(self.device)
        slat = self.shape_slat_sampler.sample(
            flow_model,
            noise,
            **cond,
            **sampler_params,
            verbose=True,
            tqdm_desc="Sampling shape SLat",
            pipeline_stage='shape_slat'
        ).samples
        if self.low_vram:
            flow_model.cpu()

        std = torch.tensor(self.shape_slat_normalization['std'])[None].to(slat.device)
        mean = torch.tensor(self.shape_slat_normalization['mean'])[None].to(slat.device)
        slat = slat * std + mean

        return slat

    def sample_shape_slat_cascade(
            self,
            lr_cond: dict,
            cond: dict,
            flow_model_lr,
            flow_model,
            lr_resolution: int,
            resolution: int,
            coords: torch.Tensor,
            sampler_params: dict = None,
            max_num_tokens: int = 49152,
    ) -> SparseTensor:
        """
        Sample structured latent with the given conditioning.

        Args:
            cond (dict): The conditioning information.
            coords (torch.Tensor): The coordinates of the sparse structure.
            sampler_params (dict): Additional parameters for the sampler.
        """
        # LR
        if sampler_params is None:
            sampler_params = {}
        noise = SparseTensor(
            feats=torch.randn(coords.shape[0], flow_model_lr.in_channels).to(self.device),
            coords=coords,
        )
        sampler_params = {**self.shape_slat_sampler_params, **sampler_params}
        if self.low_vram:
            flow_model_lr.to(self.device)
        slat = self.shape_slat_sampler.sample(
            flow_model_lr,
            noise,
            **lr_cond,
            **sampler_params,
            verbose=True,
            tqdm_desc="Sampling shape SLat",
        ).samples
        if self.low_vram:
            flow_model_lr.cpu()
        std = torch.tensor(self.shape_slat_normalization['std'])[None].to(slat.device)
        mean = torch.tensor(self.shape_slat_normalization['mean'])[None].to(slat.device)
        slat = slat * std + mean

        # Upsample
        if self.low_vram:
            self.shape_slat_decoder.to(self.device)
            self.shape_slat_decoder.low_vram = True
        hr_coords = self.shape_slat_decoder.upsample(slat, upsample_times=4)
        if self.low_vram:
            self.shape_slat_decoder.cpu()
            self.shape_slat_decoder.low_vram = False
        hr_resolution = resolution
        while True:
            quant_coords = torch.cat([
                hr_coords[:, :1],
                ((hr_coords[:, 1:] + 0.5) / lr_resolution * (hr_resolution // 16)).int(),
            ], dim=1)
            coords = quant_coords.unique(dim=0)
            num_tokens = coords.shape[0]
            if num_tokens < max_num_tokens or hr_resolution == 1024:
                if hr_resolution != resolution:
                    print(f"Due to the limited number of tokens, the resolution is reduced to {hr_resolution}.")
                break
            hr_resolution -= 128

        # Sample structured latent
        noise = SparseTensor(
            feats=torch.randn(coords.shape[0], flow_model.in_channels).to(self.device),
            coords=coords,
        )
        sampler_params = {**self.shape_slat_sampler_params, **sampler_params}
        if self.low_vram:
            flow_model.to(self.device)
        slat = self.shape_slat_sampler.sample(
            flow_model,
            noise,
            **cond,
            **sampler_params,
            verbose=True,
            tqdm_desc="Sampling shape SLat",
        ).samples
        if self.low_vram:
            flow_model.cpu()

        std = torch.tensor(self.shape_slat_normalization['std'])[None].to(slat.device)
        mean = torch.tensor(self.shape_slat_normalization['mean'])[None].to(slat.device)
        slat = slat * std + mean

        return slat, hr_resolution

    def decode_shape_slat(
            self,
            slat: SparseTensor,
            resolution: int,
    ) -> tuple[list[Mesh], list[SparseTensor]]:
        """
        Decode the structured latent.

        Args:
            slat (SparseTensor): The structured latent.

        Returns:
            List[Mesh]: The decoded meshes.
            List[SparseTensor]: The decoded substructures.
        """
        self.shape_slat_decoder.set_resolution(resolution)
        if self.low_vram:
            self.shape_slat_decoder.to(self.device)
            self.shape_slat_decoder.low_vram = True
        ret = self.shape_slat_decoder(slat, return_subs=True)
        if self.low_vram:
            self.shape_slat_decoder.cpu()
            self.shape_slat_decoder.low_vram = False
        return ret

    def sample_tex_slat(
            self,
            cond: dict,
            flow_model,
            shape_slat: SparseTensor,
            sampler_params: dict | None = None,
    ) -> SparseTensor:
        """
        Sample structured latent with the given conditioning.

        Args:
            cond (dict): The conditioning information.
            shape_slat (SparseTensor): The structured latent for shape
            sampler_params (dict): Additional parameters for the sampler.
        """
        # Sample structured latent
        if sampler_params is None:
            sampler_params = {}
        std = torch.tensor(self.shape_slat_normalization['std'])[None].to(shape_slat.device)
        mean = torch.tensor(self.shape_slat_normalization['mean'])[None].to(shape_slat.device)
        shape_slat = (shape_slat - mean) / std

        in_channels = flow_model.in_channels if isinstance(flow_model, nn.Module) else flow_model[0].in_channels
        noise = shape_slat.replace(feats=torch.randn(shape_slat.coords.shape[0], in_channels - shape_slat.feats.shape[1]).to(self.device))
        sampler_params = {**self.tex_slat_sampler_params, **sampler_params}
        if self.low_vram:
            flow_model.to(self.device)
        slat = self.tex_slat_sampler.sample(
            flow_model,
            noise,
            concat_cond=shape_slat,
            **cond,
            **sampler_params,
            verbose=True,
            tqdm_desc="Sampling texture SLat",
            pipeline_stage='texture_slat'
        ).samples
        if self.low_vram:
            flow_model.cpu()

        std = torch.tensor(self.tex_slat_normalization['std'])[None].to(slat.device)
        mean = torch.tensor(self.tex_slat_normalization['mean'])[None].to(slat.device)
        slat = slat * std + mean

        return slat

    def decode_tex_slat(
            self,
            slat: SparseTensor,
            subs: list[SparseTensor],
    ) -> SparseTensor:
        """
        Decode the structured latent.

        Args:
            slat (SparseTensor): The structured latent.

        Returns:
            SparseTensor: The decoded texture voxels
        """
        if self.low_vram:
            self.tex_slat_decoder.to(self.device)
        ret = self.tex_slat_decoder(slat, guide_subs=subs) * 0.5 + 0.5
        if self.low_vram:
            self.tex_slat_decoder.cpu()
        return ret

    @torch.no_grad()
    def decode_latent(
            self,
            shape_slat: SparseTensor,
            tex_slat: SparseTensor,
            resolution: int,
    ) -> list[MeshWithVoxel]:
        """
        Decode the latent codes.

        Args:
            shape_slat (SparseTensor): The structured latent for shape.
            tex_slat (SparseTensor): The structured latent for texture.
            resolution (int): The resolution of the output.
        """
        meshes, subs = self.decode_shape_slat(shape_slat, resolution)
        tex_voxels = self.decode_tex_slat(tex_slat, subs)
        out_mesh = []
        for m, v in zip(meshes, tex_voxels):
            m.fill_holes()
            out_mesh.append(
                MeshWithVoxel(
                    m.vertices, m.faces,
                    origin=[-0.5, -0.5, -0.5],
                    voxel_size=1 / resolution,
                    coords=v.coords[:, 1:],
                    attrs=v.feats,
                    voxel_shape=torch.Size([*v.shape, *v.spatial_shape]),
                    layout=self.pbr_attr_layout
                )
            )
        return out_mesh

    @staticmethod
    def _single_view_cond(cond: dict, view_idx: int = 0) -> dict:
        """
        Reduces multi-view conditioning to a single view, keeping only 'cond' and 'neg_cond'.
        'cond' goes from [B, V, F, HW] to [B, F, HW]. View 0 is the side view (see ExperimentInputs.get_all_img_paths()).
        """
        image_cond = cond['cond']
        if image_cond.ndim == 4:
            image_cond = image_cond[:, view_idx]
        return {'cond': image_cond, 'neg_cond': cond['neg_cond']}

    @torch.no_grad()
    def run_multi_image(
            self,
            images: list[list[Image.Image]],
            experiment: ExperimentOptions,
            num_samples: int = 1,
            seed: int = 42,
            sparse_structure_sampler_params: dict | None = None,
            shape_slat_sampler_params: dict | None = None,
            tex_slat_sampler_params: dict | None = None,
            return_latent: bool = False,
            pipeline_type: str | None = None,
            max_num_tokens: int = 49152,
            return_debug: bool | None = False,
            ss_coords: Tensor | None = None,
    ) -> tuple[list[MeshWithVoxel], dict[str, Any]]:
        """
        Run the pipeline.

        Args:
            images (list[list[Image.Image]]): The batched multiview image prompts.
            experiment (ExperimentOptions): Experiment options
            num_samples (int): The number of samples to generate.
            seed (int): The random seed.
            sparse_structure_sampler_params (dict): Additional parameters for the sparse structure sampler.
            shape_slat_sampler_params (dict): Additional parameters for the shape SLat sampler.
            tex_slat_sampler_params (dict): Additional parameters for the texture SLat sampler.
            return_latent (bool): Whether to return the latent codes.
            pipeline_type (str): The type of the pipeline. Options: '512', '1024', '1024_cascade', '1536_cascade'.
            max_num_tokens (int): The maximum number of tokens to use.
        """
        if tex_slat_sampler_params is None:
            tex_slat_sampler_params = {}
        if shape_slat_sampler_params is None:
            shape_slat_sampler_params = {}
        if sparse_structure_sampler_params is None:
            sparse_structure_sampler_params = {}
        pipeline_type = pipeline_type or self.default_pipeline_type
        torch.manual_seed(seed)
        cond_512 = pipeline_utils.get_multi_cond(self.image_cond_model, self.sparse_structure_encoder, images, 512, include_neg_cond=True, include_mask=experiment.requires_mask,
                                                 mask_maxpool_res=experiment.maxpool_res,
                                                 input_center_crop=experiment.center_crop_inputs, input_common_crop=experiment.common_crop_inputs,
                                                 input_alpha_thresh=default_input_alpha_thresh,
                                                 mask_center_crop=experiment.center_crop_mask, mask_common_crop=experiment.common_crop_mask,
                                                 mask_alpha_thresh=default_mask_alpha_thresh)
        cond_1024 = pipeline_utils.get_multi_cond(self.image_cond_model, self.sparse_structure_encoder, images, 1024, include_neg_cond=True, include_mask=experiment.requires_mask,
                                                  mask_maxpool_res=experiment.maxpool_res,
                                                  input_center_crop=experiment.center_crop_inputs, input_common_crop=experiment.common_crop_inputs,
                                                  input_alpha_thresh=default_input_alpha_thresh,
                                                  mask_center_crop=experiment.center_crop_mask, mask_common_crop=experiment.common_crop_mask,
                                                  mask_alpha_thresh=default_mask_alpha_thresh) if pipeline_type != '512' else None
        ss_res = {'512': 32, '1024': 64, '1024_cascade': 32, '1536_cascade': 32}[pipeline_type]
        ss_sampler_params = {**self.sparse_structure_sampler_params, **experiment.get_ss_sampling_params(), **sparse_structure_sampler_params}
        debug_info = {}
        if ss_coords is not None:
            coords = ss_coords
        else:
            if any(k.startswith('cond_mask') for k in cond_512.keys()):
                # quick sample for mask orientation
                pipeline_utils.run_mask_orientation_sampling(
                    self.sparse_structure_flow_model,
                    self.sparse_structure_decoder,
                    self.sparse_structure_encoder,
                    self.sparse_structure_sampler,
                    cond_512,
                    ss_res,
                    num_samples,
                    ss_sampler_params,
                    seed=seed,
                )

            coords, debug_info = self.sample_sparse_structure(
                cond_512,
                ss_res,
                num_samples,
                ss_sampler_params,
                seed=seed,
                return_debug_info=return_debug
            )
        if coords.shape[0] == 0:
            print("ERROR: No sparse coords were generated. Expect more errors")

        # The shape and texture stages use the stock TRELLIS.2 samplers, which only support single-view conditioning.
        slat_cond_512 = self._single_view_cond(cond_512)
        slat_cond_1024 = self._single_view_cond(cond_1024) if cond_1024 is not None else None

        if pipeline_type == '512':
            shape_slat = self.sample_shape_slat(
                slat_cond_512, self.shape_slat_flow_model_512,
                coords, shape_slat_sampler_params
            )
            tex_slat = self.sample_tex_slat(
                slat_cond_512, self.tex_slat_flow_model_512,
                shape_slat, tex_slat_sampler_params
            )
            res = 512
        elif pipeline_type == '1024':
            shape_slat = self.sample_shape_slat(
                slat_cond_1024, self.shape_slat_flow_model_1024,
                coords, shape_slat_sampler_params
            )
            tex_slat = self.sample_tex_slat(
                slat_cond_1024, self.tex_slat_flow_model_1024,
                shape_slat, tex_slat_sampler_params
            )
            res = 1024
        elif pipeline_type == '1024_cascade':
            shape_slat, res = self.sample_shape_slat_cascade(
                slat_cond_512, slat_cond_1024,
                self.shape_slat_flow_model_512, self.shape_slat_flow_model_1024,
                512, 1024,
                coords, shape_slat_sampler_params,
                max_num_tokens
            )
            tex_slat = self.sample_tex_slat(
                slat_cond_1024, self.tex_slat_flow_model_1024,
                shape_slat, tex_slat_sampler_params
            )
        elif pipeline_type == '1536_cascade':
            shape_slat, res = self.sample_shape_slat_cascade(
                slat_cond_512, slat_cond_1024,
                self.shape_slat_flow_model_512, self.shape_slat_flow_model_1024,
                512, 1536,
                coords, shape_slat_sampler_params,
                max_num_tokens
            )
            tex_slat = self.sample_tex_slat(
                slat_cond_1024, self.tex_slat_flow_model_1024,
                shape_slat, tex_slat_sampler_params
            )
        else:
            raise ValueError()
        torch.cuda.empty_cache()

        out_mesh = self.decode_latent(shape_slat, tex_slat, res)
        if return_latent:
            debug_info['latent'] = (shape_slat, tex_slat, res)
        if return_debug:
            debug_info['coords'] = coords
            debug_info['cond_512_mask16'] = cond_512.get('cond_mask_16', None)
            debug_info['cond_512_mask32'] = cond_512.get('cond_mask_32', None)
            debug_info['cond_512_mask64'] = cond_512.get('cond_mask_64', None)

        return out_mesh, debug_info
