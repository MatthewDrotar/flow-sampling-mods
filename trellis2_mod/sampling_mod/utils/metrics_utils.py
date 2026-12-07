import csv
import json
import math
import os
from dataclasses import asdict

import numpy as np
import torch
from scipy.spatial import cKDTree

from sampling_mod.experiment_types import (
    ExperimentInputs,
    ExperimentOptions,
    ExperimentOutputs,
)
from sampling_mod.utils.utils import coords_to_occupancy_grid, voxel_iou


def calculate_fscore(gt_coords: torch.Tensor, pred_coords: torch.Tensor, grid_size:int = 32) -> float:
    # gt and pred should be shaped [p, 3] where p is the number of points and 3 is x,y,z
    assert gt_coords.ndim == 2 and pred_coords.ndim == 2, f"Inputs needs to be shaped [p,3]. gt.shape={gt_coords.shape}, pred.shape={pred_coords.shape}"
    assert gt_coords.shape[1] == 3 and pred_coords.shape[1] == 3, f"Inputs needs to be shaped [p,3]. gt.shape={gt_coords.shape}, pred.shape={pred_coords.shape}"

    if gt_coords.shape[0] == 0 or pred_coords.shape[0] == 0:
        return 0.0

    gt = coords_to_occupancy_grid(gt_coords.detach().cpu(), grid_size) > 0
    pred = coords_to_occupancy_grid(pred_coords.detach().cpu(), grid_size) > 0

    tp = (gt & pred).sum()
    fp = (~gt & pred).sum()
    fn = (gt & ~pred).sum()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    if precision + recall > 0:
        fscore = 2 * precision * recall / (precision + recall)
        return fscore.item()
    else:
        return 0.0

def chamfer_distance(p1: torch.Tensor, p2: torch.Tensor, w1: float = 1.0, w2: float = 1.0) -> float:
    # w1 * mean_{a in p1} min_b |a-b|^2  +  w2 * mean_{b in p2} min_a |a-b|^2
    a = p1.detach().cpu().double().numpy()
    b = p2.detach().cpu().double().numpy()
    d_ab, _ = cKDTree(b).query(a, k=1, workers=-1)  # Euclidean distances, a -> nearest b
    d_ba, _ = cKDTree(a).query(b, k=1, workers=-1)
    return float(w1 * np.mean(d_ab ** 2) + w2 * np.mean(d_ba ** 2))

def calculate_chamfer_distance(gt_coords: torch.Tensor, pred_coords: torch.Tensor) -> float:
    # gt and pred should be shaped [p, 3] where p is the number of points and 3 is x,y,z
    assert gt_coords.ndim == 2 and pred_coords.ndim == 2, f"Inputs needs to be shaped [p,3]. gt.shape={gt_coords.shape}, pred.shape={pred_coords.shape}"
    assert gt_coords.shape[1] == 3 and pred_coords.shape[1] == 3, f"Inputs needs to be shaped [p,3]. gt.shape={gt_coords.shape}, pred.shape={pred_coords.shape}"

    if gt_coords.shape[0] == 0 or pred_coords.shape[0] == 0:
        return math.inf  # lower is better, so if there are no points generated, return the worst possible metric = infinity.

    cd = chamfer_distance(
        gt_coords,
        pred_coords,
        w1=0.5, w2=0.5, # w1, w2 set to 1/2 to match the definition of CD in the TRELLIS.2 paper.
    )

    return cd

def calculate_iou(gt_grid: torch.Tensor, pred_grid: torch.Tensor) -> float:
    # gt and pred should be shaped like [32, 32, 32]
    return voxel_iou(pred_grid, gt_grid).item()

def read_metrics(experiment_basepath: str, experiment_id: str, sample_id: str) -> ExperimentOutputs:
    import os
    json_filename = os.path.join(experiment_basepath, experiment_id, sample_id, "metrics.json")
    with open(json_filename, 'r') as f:
        m = json.load(f)
    r = ExperimentOutputs(fscore=m['fscore'], chamfer_dist=m['chamfer_dist'],iou=m['iou'], gt_rotation=m['gt_rotation'], inference_duration=m['inference_duration'])
    return r

def write_results(results_basedir: str, samples: list[ExperimentInputs], experiment: ExperimentOptions, results: list[ExperimentOutputs]):
    if len(samples) == 0:
        return
    exp_name = f"{experiment}"
    exp_output_dir = os.path.join(results_basedir, exp_name)
    def assemble_row(s: ExperimentInputs, e: ExperimentOptions, r: ExperimentOutputs) -> dict:
        return {
            "sample_name": s.sample_subdir,
            **asdict(e),
            **asdict(r)
        }

    # use first sample/result to get header names
    metrics_columns = list(assemble_row(samples[0], experiment, results[0]).keys())

    # write to the experiment output directory and base output dir
    with open(os.path.join(exp_output_dir, "metrics.csv"), "a") as f:
        writer = csv.DictWriter(f, fieldnames=metrics_columns)
        if f.tell() == 0:
            writer.writeheader()
        with open(os.path.join(results_basedir, "metrics_all.csv"), "a") as f_all:
            writer_all = csv.DictWriter(f_all, fieldnames=metrics_columns)
            if f_all.tell() == 0:
                writer_all.writeheader()

            for sample, result in zip(samples, results, strict=True):
                writer.writerow(assemble_row(sample, experiment, result))
                writer_all.writerow(assemble_row(sample, experiment, result))
