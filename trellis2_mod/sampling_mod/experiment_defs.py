import re

from sampling_mod.experiment_types import ExperimentOptions
from sampling_mod.utils.utils import MultiConditioningMethod


def get_thesis_experiments() -> list[ExperimentOptions]:
    return [
        ExperimentOptions('baseline', False, 'single_sideview'),
        ExperimentOptions('E1_alt', False, 'guidance_alternating', steps=24),
        ExperimentOptions('E2_mc', False, 'guidance_additive', guidance_strength=15.0, center_crop_inputs=True, common_crop_inputs=True),
        ExperimentOptions('E3_md', False, 'guidance_masked_avg', guidance_strength=15.0, center_crop_inputs=True, common_crop_inputs=True),
        ExperimentOptions('E4_mc_lmask', False, 'guidance_additive', guidance_strength=15.0, mask_strength=1.0, mask_strength_sched_t_lin=True, mask_strength_sched_t_int=0.4, mask_interpolation='eci'),
        ExperimentOptions('E5_md_lmask', False, 'guidance_masked_avg', guidance_strength=15.0, mask_strength=1.0, mask_strength_sched_t_lin=True, mask_strength_sched_t_int=0.4, mask_interpolation='eci'),
        ExperimentOptions('E6_md_vmask', False, 'guidance_masked_avg', guidance_strength=15.0, guidance_reward_scale=0.20, mask_strength_sched_t_lin=True, mask_strength_sched_t_int=0.4, mask_interpolation='eci'),
        ExperimentOptions('E7_md_lvmask', False, 'guidance_masked_avg', guidance_strength=15.0, mask_strength=1.0, guidance_reward_scale=0.1, mask_strength_sched_t_lin=True, mask_strength_sched_t_int=0.4, mask_interpolation='eci'),
    ]


def get_mask_variant_experiments() -> list[ExperimentOptions]:
    return [
        ExperimentOptions('ME3_md', False, 'guidance_masked_avg', guidance_strength=15.0, center_crop_inputs=True, common_crop_inputs=True),
        ExperimentOptions('ME5_md_lmask_eci_12_tlin', False, 'guidance_masked_avg', guidance_strength=15.0, mask_strength=1.2, mask_strength_sched_t_lin=True, mask_strength_sched_t_int=0.0, mask_interpolation='eci'),
        ExperimentOptions('ME5_md_lmask_eci_10_tlin', False, 'guidance_masked_avg', guidance_strength=15.0, mask_strength=1.0, mask_strength_sched_t_lin=True, mask_strength_sched_t_int=0.0, mask_interpolation='eci'),
        ExperimentOptions('ME5_md_lmask_eci_10_tlin_04', False, 'guidance_masked_avg', guidance_strength=15.0, mask_strength=1.0, mask_strength_sched_t_lin=True, mask_strength_sched_t_int=0.4, mask_interpolation='eci'),
        ExperimentOptions('ME5_md_lmask_eci_12_notlin', False, 'guidance_masked_avg', guidance_strength=15.0, mask_strength=1.2, mask_strength_sched_t_lin=False, mask_strength_sched_t_int=0.0, mask_interpolation='eci'),
        ExperimentOptions('ME5_md_lmask_eci_10_notlin', False, 'guidance_masked_avg', guidance_strength=15.0, mask_strength=1.0, mask_strength_sched_t_lin=False, mask_strength_sched_t_int=0.0, mask_interpolation='eci'),
        ExperimentOptions('ME5_md_lmask_eci_10_notlin_04', False, 'guidance_masked_avg', guidance_strength=15.0, mask_strength=1.0, mask_strength_sched_t_lin=False, mask_strength_sched_t_int=0.4, mask_interpolation='eci'),
        ExperimentOptions('ME5_md_lmask_xt', False, 'guidance_masked_avg', guidance_strength=15.0, mask_strength=1.0, mask_strength_sched_t_lin=True, mask_strength_sched_t_int=0.0, mask_interpolation='x_t'),
        ExperimentOptions('ME6_md_vmask_eci_01_tlin', False, 'guidance_masked_avg', guidance_strength=15.0, guidance_reward_scale=0.1, mask_strength_sched_t_lin=True, mask_strength_sched_t_int=0.0, mask_interpolation='eci'),
        ExperimentOptions('ME6_md_vmask_eci_01_notlin', False, 'guidance_masked_avg', guidance_strength=15.0, guidance_reward_scale=0.1, mask_strength_sched_t_lin=False, mask_strength_sched_t_int=0.0, mask_interpolation='eci'),
        ExperimentOptions('ME6_md_vmask_xt', False, 'guidance_masked_avg', guidance_strength=15.0, guidance_reward_scale=0.01, mask_strength_sched_t_lin=True, mask_strength_sched_t_int=0.0, mask_interpolation='x_t'),
        ExperimentOptions('ME6_md_vmask_eci_tlin_04', False, 'guidance_masked_avg', guidance_strength=15.0, guidance_reward_scale=0.20, mask_strength_sched_t_lin=True, mask_strength_sched_t_int=0.4, mask_interpolation='eci'),
        ExperimentOptions('ME7_md_lvmask_xt', False, 'guidance_masked_avg', guidance_strength=15.0, mask_strength=1.0, guidance_reward_scale=0.005, mask_strength_sched_t_lin=True, mask_strength_sched_t_int=0.0, mask_interpolation='x_t'),
        ExperimentOptions('ME7_md_lvmask_eci_tlin_04', False, 'guidance_masked_avg', guidance_strength=15.0, mask_strength=1.0, guidance_reward_scale=0.1, mask_strength_sched_t_lin=True, mask_strength_sched_t_int=0.4, mask_interpolation='eci'),
    ]


def get_baseline_variant_experiments() -> list[ExperimentOptions]:
    return [
        ExperimentOptions('', False, 'single_sideview', 0, 'neg_cond', 12, 0, '512'),
        ExperimentOptions('', False, 'single_frontview', 0, 'neg_cond', 12, 0, '512'),
        ExperimentOptions('', False, 'single_sideview', 0, 'neg_cond', 30, 0, '512'),
        ExperimentOptions('', False, 'single_frontview', 0, 'neg_cond', 30, 0, '512'),
        ExperimentOptions('', False, 'single_sideview', 0, 'neg_cond', 12, 0, '1024'),
        ExperimentOptions('', False, 'single_frontview', 0, 'neg_cond', 12, 0, '1024'),
        ExperimentOptions('', False, 'single_sideview', 0, 'neg_cond', 30, 0, '1024'),
        ExperimentOptions('', False, 'single_frontview', 0, 'neg_cond', 30, 0, '1024'),
    ]


def get_core_options_sweep_experiments(multi_cond_method: MultiConditioningMethod) -> list[ExperimentOptions]:
    from dataclasses import replace
    all_experiments = []
    base_params = ExperimentOptions(f'sweep_{multi_cond_method}', False, multi_cond_method, 0.00, 'mask', 12, 0.00, '512',
                                    center_crop_inputs=True, common_crop_inputs=False,
                                    )

    steps = [12, 24, 36]
    guidance_strengths = [4, 7.5, 11, 15, 20]
    guidance_intervals = [
        [0.3, 1.0],
        [0.6, 1.0],
    ]
    time_rescales = [5.0, 3.0]

    # Sweep cropping on/off
    for rescale_t in time_rescales:
        for guidance_interval in guidance_intervals:
            for guidance_strength in guidance_strengths:
                for step in steps:
                    all_experiments.append(
                        replace(base_params,
                                experiment_id=f'sweep_{multi_cond_method}_step{step}_cfg={guidance_strength}_guideintr={guidance_interval[0]}_tscl{rescale_t}',
                                guidance_strength=guidance_strength,
                                steps=step,
                                ss_rescale_t=rescale_t,
                                ss_guidance_interval=guidance_interval,
                                )
                    )

    return all_experiments


def get_all_option_combinations() -> list[ExperimentOptions]:
    flow_steps = [12, 30, 50, 100]
    multi_cond_method: list[MultiConditioningMethod] = ['single_sideview', 'single_frontview', 'guidance_alternating', 'guidance_additive', 'guidance_masked_avg']
    mask_strengths = [0, 0.25, 0.5, 0.75, 1.0]
    mask_latent_source = ['neg_cond', 'mask', 'empty']
    guidance_scales = [0, 10000, 100000, 200000]

    params: list[ExperimentOptions] = []

    for steps in flow_steps:
        for cond_method in multi_cond_method:
            for guidance_scale in guidance_scales:
                for mask_source in mask_latent_source:
                    for mask_strength in mask_strengths:
                        p = ExperimentOptions(
                            experiment_id=f'fullsweep_{len(params)}',
                            use_render_style=False,
                            multi_cond_method=cond_method,
                            mask_strength=mask_strength,
                            mask_latent_source=mask_source,
                            steps=steps,
                            guidance_reward_scale=guidance_scale,
                            pipeline_type='512'
                        )
                        params.append(p)

    return params


def get_experiment_id_label(experiment_name: str):
    exp_id_map = {
        'baseline1': 'BASELINE',
        'baseline2': 'BASELINE',
        'baseline': 'BASELINE',
    }
    if experiment_name in exp_id_map:
        return exp_id_map[experiment_name]
    elif exp_match := re.match(r"(E\d+)_", experiment_name):
        return exp_match.group(1)
    else:
        return experiment_name
