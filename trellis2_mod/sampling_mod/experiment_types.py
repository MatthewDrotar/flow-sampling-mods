import os
from dataclasses import dataclass, field

from sampling_mod.utils.utils import MultiConditioningMethod


@dataclass
class ExperimentOptions:
    experiment_id: str
    use_render_style: bool
    multi_cond_method: MultiConditioningMethod
    mask_strength: float = 0.0
    mask_latent_source: str = 'empty'
    steps: int = 12
    guidance_reward_scale: float = 0.0
    pipeline_type: str = '512'
    guidance_strength: float = 7.5
    center_crop_inputs: bool = True
    common_crop_inputs: bool = True
    center_crop_mask: bool = True
    common_crop_mask: bool = True
    ss_guidance_interval: list[float] = field(default_factory=lambda: [0.6, 1.0])
    ss_guidance_rescale: float = 0.7
    ss_rescale_t: float = 5.0
    alt_weight: float = 1.0
    maxpool_res: int = 128
    mask_interpolation: str = 'eci'  # 'eci', 'x_t'
    mask_strength_sched_t_int: float = 0.5
    mask_strength_sched_t_lin: bool = True

    @property
    def style(self) -> str:
        return "rendered" if self.use_render_style else "flat"

    @property
    def requires_mask(self) -> bool:
        return self.mask_strength > 0.0 or self.guidance_reward_scale > 0.0 or self.multi_cond_method in {'guidance_masked_avg'}

    def __repr__(self):
        return f"{self.experiment_id}"

    def get_ss_sampling_params(self):
        return {
            'guidance_interval': self.ss_guidance_interval,
            'guidance_rescale': self.ss_guidance_rescale,
            'guidance_strength': self.guidance_strength,
            'rescale_t': self.ss_rescale_t,

            'steps': self.steps,
            'multi_cond_method': self.multi_cond_method,
            'mask_strength': self.mask_strength,
            'mask_latent_source': self.mask_latent_source,
            'guidance_reward_scale': self.guidance_reward_scale,
            'alt_weight': self.alt_weight,
            'mask_interpolation': self.mask_interpolation,
            'mask_strength_sched_t_int': self.mask_strength_sched_t_int,
            'mask_strength_sched_t_lin': self.mask_strength_sched_t_lin,
        }

    @staticmethod
    def load_from_json(json_path: str) -> 'ExperimentOptions':
        import inspect
        import json
        with open(json_path, 'r') as f:
            data = json.load(f)
            valid_fields = set(inspect.signature(ExperimentOptions).parameters)
            filtered_data = {k: v for k, v in data.items() if k in valid_fields}
            return ExperimentOptions(**filtered_data)


@dataclass
class ExperimentInputs:
    original_front_path: str
    original_side_path: str
    front_path: str
    side_path: str
    voxel_path: str
    sample_subdir: str
    sample_sha256: str

    @property
    def front_base_filename(self) -> str:
        return os.path.splitext(os.path.basename(self.front_path))[0]

    @property
    def side_base_filename(self) -> str:
        return os.path.splitext(os.path.basename(self.side_path))[0]

    def get_sample_output_dir(self, experiment_basedir: str) -> str:
        return os.path.join(experiment_basedir, self.sample_subdir)

    def get_render_dir(self, base_dir: str) -> str:
        return os.path.join(base_dir, "renders", self.sample_subdir)

    def get_all_img_paths(self) -> list:
        return [self.side_path, self.front_path]


@dataclass
class ExperimentOutputs:
    fscore: float
    chamfer_dist: float
    iou: float
    gt_rotation: tuple[int, int, int]
    inference_duration: float
