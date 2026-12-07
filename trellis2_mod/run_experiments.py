import json
import os
import shutil
import time
from dataclasses import asdict
from typing import Any

import o_voxel
import torch
from configargparse import ArgumentParser
from PIL import Image
from torch import Tensor

from sampling_mod import experiment_defs, my_pipeline
from sampling_mod.dataset_types import PrerenderedDataset
from sampling_mod.experiment_types import (
    ExperimentInputs,
    ExperimentOptions,
    ExperimentOutputs,
)
from sampling_mod.my_pipeline import (
    MyTrellis2ImageTo3DPipeline,
    default_input_alpha_thresh,
    default_mask_alpha_thresh,
)
from sampling_mod.utils.metrics_utils import (
    calculate_chamfer_distance,
    calculate_fscore,
    calculate_iou,
    write_results,
)
from sampling_mod.utils.pipeline_utils import (
    get_multi_cond,
    load_my_pipeline,
    run_mask_orientation_sampling,
    sample_sparse_structure,
)
from sampling_mod.utils.utils import (
    coords_to_occupancy_grid,
    find_best_fit_orientation,
    occupancy_grid_to_coords,
    occupancy_grid_to_coords_batched,
    read_dual_grid_voxel,
    save_latent_state,
    save_point_cloud,
)

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

pipeline: MyTrellis2ImageTo3DPipeline
sampling_seed = my_pipeline.default_seed


def run_full_inference(experiment: ExperimentOptions, images_batched: list[list[Image.Image]], save_latent_output: bool) -> tuple[Any, Any, Any, Any]:
    print("Running batch through pipeline...")
    sampler_params = experiment.get_ss_sampling_params()
    meshes, debug_info = pipeline.run_multi_image(
        images=images_batched,
        experiment=experiment,
        num_samples=len(images_batched),
        seed=sampling_seed,
        sparse_structure_sampler_params=sampler_params,
        shape_slat_sampler_params={},
        tex_slat_sampler_params={},
        return_latent=save_latent_output,
        pipeline_type=experiment.pipeline_type,
        return_debug=True,
    )
    coords_batched = debug_info['coords']
    latents = debug_info['latent']
    ss_t = debug_info['ss_t']
    return coords_batched, latents, meshes, ss_t


def run_ss_inference(batch_inputs: list[ExperimentInputs], batch_size: int, cond: dict[Any, Any], experiment: ExperimentOptions, ss_res: int) \
        -> tuple[Tensor, dict[Any, Any], list[Any], list[Any]]:
    sampler_params = experiment.get_ss_sampling_params()
    assert len(batch_inputs) == batch_size

    # quick sample for mask orientation
    if any(k.startswith('cond_mask') for k in cond):
        run_mask_orientation_sampling(
            pipeline.sparse_structure_flow_model,
            pipeline.sparse_structure_decoder,
            pipeline.sparse_structure_encoder,
            pipeline.sparse_structure_sampler,
            cond,
            ss_res,
            len(batch_inputs),
            sampler_params,
            seed=sampling_seed,
        )

    coords_batched, _ = sample_sparse_structure(
        pipeline.sparse_structure_flow_model,
        pipeline.sparse_structure_decoder,
        pipeline.sparse_structure_encoder,
        pipeline.sparse_structure_sampler,
        cond=cond,
        resolution=ss_res,
        num_samples=len(batch_inputs),
        sampler_params=sampler_params,
        seed=sampling_seed,
        return_debug_info=False)
    latents = {}
    meshes = []
    ss_t = []
    return coords_batched, latents, meshes, ss_t


def run_experiment(
        ss_only: bool,
        batch_inputs: list[ExperimentInputs],
        experiment: ExperimentOptions,
        experiment_basedir: str,
        save_latent_output: bool = True,
        save_mask_constraint: bool = True,
        save_mesh_output: bool = False,
) -> list[ExperimentOutputs]:
    pipeline_type = experiment.pipeline_type
    ss_res = 64 if pipeline_type == '1024' else 32
    batch_size = len(batch_inputs)

    for inputs in batch_inputs:
        os.makedirs(inputs.get_sample_output_dir(experiment_basedir), exist_ok=True)

    # Save experiment options to output folder
    with open(os.path.join(experiment_basedir, "experiment_options.json"), "w") as f:
        jdict = asdict(experiment)
        jdict['ss_res'] = ss_res
        jdict['batch_size'] = batch_size
        jdict['ss_only'] = ss_only
        json.dump(jdict, f, indent=4)

    images_batched = []
    for inputs in batch_inputs:
        input_image_list = [Image.open(p) for p in inputs.get_all_img_paths()]
        images_batched.append(input_image_list)

    cond = get_multi_cond(pipeline.image_cond_model, pipeline.sparse_structure_encoder, images_batched, resolution=512,
                          include_neg_cond=True, include_mask=experiment.requires_mask,
                          mask_maxpool_res=experiment.maxpool_res,
                          input_center_crop=experiment.center_crop_inputs, input_common_crop=experiment.common_crop_inputs, input_alpha_thresh=default_input_alpha_thresh,
                          mask_center_crop=experiment.center_crop_mask, mask_common_crop=experiment.common_crop_mask, mask_alpha_thresh=default_mask_alpha_thresh)

    #### ---- BEGIN INFERENCE ---- ####
    inf_start_time = time.perf_counter()
    if ss_only:
        coords_batched, latents, meshes, sample_vis = run_ss_inference(batch_inputs, batch_size, cond, experiment, ss_res)
    else:
        coords_batched, latents, meshes, sample_vis = run_full_inference(experiment, images_batched, save_latent_output)
    inf_end_time = time.perf_counter()
    inf_duration = (inf_end_time - inf_start_time) / batch_size
    #### ---- END INFERENCE ---- ####

    print("Saving experiment outputs/artifacts")
    scores: list[ExperimentOutputs] = []
    for b in range(len(batch_inputs)):
        output_dir = batch_inputs[b].get_sample_output_dir(experiment_basedir)
        base_filename = batch_inputs[b].sample_subdir
        voxel_path = batch_inputs[b].voxel_path

        print(f" Saving outputs for sample {base_filename} to {output_dir} ...")

        if latents and save_latent_output:
            print(f" ... Saving latent mesh representations for sample {base_filename}")
            (shape_slat, tex_slat, res) = latents  # slats are of type SparseTensor
            save_latent_state(os.path.join(output_dir, 'pred_latent_mesh.npz'), shape_slat, tex_slat, res)

        if save_mask_constraint and experiment.requires_mask:
            # Save the sparse structure mask at several resolutions
            print(f" ... Saving sparse structure voxel masks used for sample {base_filename}")
            cond_mask16 = cond['cond_mask_16']
            cond_mask32 = cond['cond_mask_32']
            cond_mask64 = cond['cond_mask_64']
            save_point_cloud(occupancy_grid_to_coords_batched(cond_mask16[b]), os.path.join(output_dir, f"{base_filename}_mask16.ply"))
            save_point_cloud(occupancy_grid_to_coords_batched(cond_mask32[b]), os.path.join(output_dir, f"{base_filename}_mask32.ply"))
            save_point_cloud(occupancy_grid_to_coords_batched(cond_mask64[b]), os.path.join(output_dir, f"{base_filename}_mask64.ply"))

        # Simplify the predicted mesh
        if meshes and save_mesh_output:
            mesh = meshes[b]
            print(f" ... Simplifying mesh from sample {base_filename}")
            mesh.simplify(16777216)  # nvdiffrast limit
            torch.cuda.empty_cache()

            print(f" ... Saving predicted mesh for sample {base_filename}")
            glb = o_voxel.postprocess.to_glb(
                vertices=mesh.vertices,
                faces=mesh.faces,
                attr_volume=mesh.attrs,
                coords=mesh.coords,
                attr_layout=mesh.layout,
                voxel_size=mesh.voxel_size,
                aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
                decimation_target=1000000,
                texture_size=4096,
                remesh=True,
                remesh_band=1,
                remesh_project=0,
                verbose=False
            )
            glb.export(os.path.join(output_dir, f"{base_filename}.glb"), extension_webp=True)

        # Save the sparse structure point cloud
        coords = coords_batched[coords_batched[:, 0] == b][:, 1:]  # position 0 of second dim is the batch number, so check it against 'b'
        print(f" ... Saving predicted sparse structure point cloud for sample {base_filename}")
        if coords.shape[0] == 0:
            print(f" ... No coords predicted for sample {base_filename}. Saving empty point cloud.")
        save_point_cloud(coords, os.path.join(output_dir, f"{base_filename}_pred_ss.ply"))

        #### --- SAVE METRICS ---- ####
        coords_gt = read_dual_grid_voxel(voxel_path, target_resolution=ss_res)  # we're using ground truth voxel res of 256, so downsample to ss_res

        # Reorient ground truth to find the best match with the pred orientation
        grid_gt = coords_to_occupancy_grid(coords_gt, ss_res)
        grid_pred = coords_to_occupancy_grid(coords, ss_res).detach().cpu()
        (yaw_k, pitch_k, roll_k), best_grid_gt = find_best_fit_orientation(grid_gt, grid_pred, turntable_only=False, for_eval_metrics=True)
        if best_grid_gt is not None:
            grid_gt = best_grid_gt
            coords_gt = occupancy_grid_to_coords(grid_gt)
        print(f" ... Saving ground truth (reoriented) sparse structure point cloud for sample {base_filename}")
        save_point_cloud(coords_gt, os.path.join(output_dir, f"{base_filename}_gt_ss.ply"))

        # Compare predicted point cloud to the ground truth voxel
        fscore = calculate_fscore(coords_gt, coords, grid_size=ss_res)
        chamfer_dist = calculate_chamfer_distance(coords_gt, coords)
        iou = calculate_iou(grid_gt, grid_pred)

        score = ExperimentOutputs(fscore, chamfer_dist, iou, (yaw_k, pitch_k, roll_k), inf_duration)
        print(f" ... Saving metrics for sample {base_filename}")
        with open(os.path.join(output_dir, "metrics.json"), 'w') as fd:
            json.dump(asdict(score), fd, indent=4)

        scores.append(score)
    return scores


def run_experiments_on_batch(samples: list[ExperimentInputs], experiment: ExperimentOptions, results_basedir: str, sparse_struct_only: bool = True):
    exp_name = f"{experiment}"
    exp_output_dir = os.path.join(results_basedir, exp_name)
    print(f"run_experiment {os.path.basename(results_basedir)} / {exp_name}")

    # reset image paths of samples/inputs because they may have gotten overwritten by a previous experiment
    for sample in samples:
        sample.front_path = sample.original_front_path
        sample.side_path = sample.original_side_path

    for i, sample in enumerate(samples):
        sample_output_dir = sample.get_sample_output_dir(exp_output_dir)
        os.makedirs(sample_output_dir, exist_ok=True)
        shutil.copy2(sample.original_front_path, f"{sample_output_dir}/")
        shutil.copy2(sample.original_side_path, f"{sample_output_dir}/")
        with open(os.path.join(sample_output_dir, "input_paths.json"), "w") as file:
            json.dump(asdict(sample), file, indent=4)

    # Skip the experiment batch if all samples already have a 'metrics.json' in their output directory
    experiment_batch_exists = all([os.path.exists(os.path.join(sample.get_sample_output_dir(exp_output_dir), "metrics.json")) for sample in samples])
    if experiment_batch_exists:
        print(" !!! Skipping experiment batch because all samples already have a 'metrics.json' in their output directory")
        return

    results = run_experiment(sparse_struct_only, samples, experiment, exp_output_dir)
    write_results(results_basedir, samples, experiment, results)


def run_experiments_on_dataset(dataset: PrerenderedDataset, experiment_run_name: str, experiment_defs: list[ExperimentOptions], output_basedir: str,
                               target_case_ids: list[str] | None = None, ss_only: bool = False, batch_size: int = 1, sample_limit=0):
    # load dataset metadata
    print("Reading dataset metadata...")

    all_samples = dataset.get_toys4k_experiment_inputs(limit=sample_limit, target_sample_ids=target_case_ids)
    total_sample_count = len(all_samples)
    samples_batched = dataset.batch_experiment_inputs(all_samples, batch_size=batch_size)
    results_basedir = os.path.join(output_basedir, experiment_run_name)

    for b, batch_samples in enumerate(samples_batched):
        sample_ids = [sample.sample_subdir for sample in batch_samples]
        print(f"Processing sample batch [{(b * batch_size + 1)}..{(b * batch_size + batch_size)}/{total_sample_count}] {','.join(sample_ids)}")
        start_time = time.perf_counter()

        for h, experiment_params in enumerate(experiment_defs):
            print(f" ... {h}: {experiment_params}")
            run_experiments_on_batch(batch_samples, experiment_params, results_basedir, ss_only)

        batch_elapsed_time = time.perf_counter() - start_time
        batch_seconds_per_sample = batch_elapsed_time / len(batch_samples)
        total_samples_completed = (b * batch_size + len(batch_samples))
        total_remaining_time_mins = (total_sample_count - total_samples_completed) * (batch_elapsed_time / len(batch_samples)) / 60.0
        print(f" ... batch of {len(batch_samples)} samples x {len(experiment_defs)} experiments processed in {batch_elapsed_time:.2f} seconds ({batch_seconds_per_sample:.2f} seconds/sample) - remaining time: {total_remaining_time_mins:.2f} minutes")
    print("run_experiments_on_dataset done")


def init_pipeline():
    print("Loading TRELLIS.2 inference pipeline models...")
    global pipeline
    pipeline = load_my_pipeline()
    pipeline.low_vram = False
    pipeline.preload_all_models()


def run_thesis_experiments(output_basedir: str, dataset: PrerenderedDataset):
    experiment_run_name = "thesis_results"
    experiments = experiment_defs.get_thesis_experiments()
    run_experiments_on_dataset(dataset, experiment_run_name, experiments, output_basedir, ss_only=True, batch_size=1)


def main():
    parser = ArgumentParser(description="Runs sampling experiments on a dataset.")
    parser.add_argument("--trellis_dataset_basepath", type=str,
                        help="Path to a 3D dataset downloaded and processed using the TRELLIS.2 data_toolkit",
                        required=True, env_var="TRELLIS_DATASET_BASEPATH")
    parser.add_argument("--prerender_dataset_basepath", type=str,
                        help="Path to a prerendered image dataset created using the accompanied Dataset Prerendering tool (Unity Engine project)",
                        required=True, env_var="PRERENDERED_DATASET_BASEPATH")
    parser.add_argument("--output_path", type=str,
                        help="The path the output will be dumped to.",
                        required=True, env_var="EXPERIMENT_OUTPUT_BASEPATH")
    args = parser.parse_args()

    init_pipeline()
    dataset = PrerenderedDataset(args.trellis_dataset_basepath, args.prerender_dataset_basepath)
    run_thesis_experiments(args.output_path, dataset)


if __name__ == '__main__':
    main()
