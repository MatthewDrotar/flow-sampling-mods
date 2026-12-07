import math
import os
import re
from typing import Literal

import einops as ops
import imageio
import numpy as np
import open3d as o3d
import torch
from o_voxel.io import vxz
from PIL import Image
from torch import Tensor
from torchvision import transforms
from trellis2.modules.sparse.basic import SparseTensor

MultiConditioningMethod = Literal[
    'single_frontview',
    'single_sideview',
    'guidance_additive',
    'guidance_alternating',
    'guidance_masked_avg',
    'guidance_orthogonal',
]

def occupancy_grid_to_coords_with_value(grid_tensor: Tensor) -> Tensor:
    # returns  [points, coord_value] where coord_value = [x_coord, y_coord, z_coord, value_at_point]
    assert grid_tensor.ndim == 3, f"Expected 3D voxel grid like [x,y,z], got {grid_tensor.shape} shaped tensor"
    indices = torch.argwhere(grid_tensor > 0)
    values = grid_tensor[grid_tensor > 0]
    points = torch.cat([indices, values.unsqueeze(1)], dim=1)
    return points # [262144, 4] where dim1=[x_coord, y_coord, z_coord, value]

def occupancy_grid_to_coords(grid_tensor: Tensor) -> Tensor:
    # returns tensor [points, coord] where coord = [x_coord, y_coord, z_coord]
    # returns shape [point_count, 3] where the 3 values in dim1 are [x_coord, y_coord, z_coord]
    assert grid_tensor.ndim == 3, f"Expected 3D [x,y,z] voxel grid, got {grid_tensor.shape} shaped tensor"
    coords = torch.argwhere(grid_tensor > 0)[:, [0, 1, 2]].int()
    return coords

def occupancy_grid_to_coords_batched(grid_tensor: Tensor) -> Tensor:
    # returns tensor [points, coord] where coord = [batch_num, x_coord, y_coord, z_coord]
    # returns shape [point_count, 4] where the 4 values in dim1 are [batch, x_coord, y_coord, z_coord]
    assert grid_tensor.ndim == 3 or grid_tensor.ndim == 4, f"Expected 3D [x,y,z] or [B,x,y,z] voxel grid, got {grid_tensor.shape} shaped tensor"
    if grid_tensor.ndim == 3:
        grid_tensor = grid_tensor.unsqueeze(0) # unsqueeze to add batch dimension for code consistency with the 'decoded' output in 'sample_sparse_structure' pipeline
    coords = torch.argwhere(grid_tensor > 0)[:, [0, 1, 2, 3]].int()
    return coords

def coords_to_occupancy_grid(coords: torch.Tensor, resolution: int):
    # handles batched and unbatched coords, where dim2[0] == batch number
    # coords are expected to be like 'decoded' from 'sample_sparse_structure'.
    if coords.shape[1] == 4:
        if (coords[:, 1:] >= resolution).any() or (coords < 0).any():
            raise ValueError(f"coords out of bounds. Got {coords.shape} coords and resolution {resolution}")
        batch_size = coords[:, 0].detach().cpu().max().int().item() + 1
        occ = torch.zeros((batch_size, resolution, resolution, resolution), dtype=torch.bool, device=coords.device)
        occ[coords[:, 0], coords[:, 1], coords[:, 2], coords[:, 3]] = True
    elif coords.shape[1] == 3:
        if (coords >= resolution).any() or (coords < 0).any():
            raise ValueError(f"coords out of bounds. Got {coords.shape} coords and resolution {resolution}")
        occ = torch.zeros(resolution, resolution, resolution, dtype=torch.bool, device=coords.device)
        occ[coords[:, 0], coords[:, 1], coords[:, 2]] = True
    else:
        raise ValueError(f"coords second dimension must be 3 (x y z) or 4 (batch x y z). Got {coords.shape[1]}")
    return occ

def voxel_iou(pred_grid: torch.Tensor, gt_grid: torch.Tensor) -> torch.Tensor:
    # handles batched [B,X,Y,Z] or unbatched [X,Y,Z]
    # returns shape [] or [B]. Two empty grids give NaN.
    if pred_grid.shape != gt_grid.shape:
        raise ValueError(f"Shape mismatch: pred={tuple(pred_grid.shape)}, gt={tuple(gt_grid.shape)}")
    pred = pred_grid.bool().flatten(-3)
    gt = gt_grid.bool().flatten(-3)
    intersection = (pred & gt).sum(-1).float()
    union = (pred | gt).sum(-1).float()
    return intersection / union

convert_to_tensor = transforms.ToTensor()
def get_mask_grid(image: Image.Image, grid_dim: int, image_viewpoint: Literal['front', 'right_side'], rotate180: bool = False, mask_threshold: float = 0.5):
    """

    Args:
        image: front view or side view
        grid_dim: desired 3D grid size (per dimension)
        image_viewpoint: indicates this viewpoint of the provided image

    Returns:
        3D grid of the 3D image projected into 3D space, where forward is +Y, right is +X, and up is +Z.
        The resulting character faces the -Y (backwards) direction. aka, the camera points toward the forward +Y direction.
    """
    if max(image.size) > grid_dim:
        image = image.resize((grid_dim, grid_dim), resample=Image.Resampling.BILINEAR)
    alpha_mask = convert_to_tensor(image)[3, :, :]  # --> [16,16]
    alpha_mask = (alpha_mask > mask_threshold).float()
    # tensor = convert_to_tensor(image)[3, :, :].unsqueeze(0)  # --> [16,16]
    # kernel_size = math.floor(image.size[0] / grid_dim)
    # alpha_mask = torch.max_pool2d(tensor, kernel_size=kernel_size, stride=kernel_size).squeeze(0)
    alpha_mask = alpha_mask.flipud() # PIL images use index (0,0) for top left but we need (0,0) for bottom left, so flip the vertical
    if image_viewpoint == 'front':
        # image will be on xz plane. x => x, y => z
        # add 3rd dimension
        alpha_mask_grid = alpha_mask.unsqueeze(-1)  # --> [16, 16, 1]
        # move y dimension to z dimension
        alpha_mask_grid = ops.rearrange(alpha_mask_grid, "up right new -> right new up")
        # expand xz plane into the y axis
        alpha_mask_grid = ops.repeat(alpha_mask_grid, "right forward up -> right (repeat forward) up", repeat=grid_dim)
    elif image_viewpoint == 'right_side':
        # image will be on yz plane. x => y, y => z
        # add 3rd dimension
        alpha_mask_grid = alpha_mask.unsqueeze(-1)  # --> [16, 16, 1]
        # move x->y and y->z dimension
        alpha_mask_grid = ops.rearrange(alpha_mask_grid, "up forward new -> new forward up")
        # expand yz plane into the x axis
        alpha_mask_grid = ops.repeat(alpha_mask_grid, "right forward up -> (repeat right) forward up", repeat=grid_dim)
    else:
        raise ValueError(f"Invalid image viewpoint: {image_viewpoint}")

    # most objects seem to want to be oriented facing the +Y direction so rotate 180 around the Z axis
    if rotate180:
        alpha_mask_grid = torch.rot90(alpha_mask_grid, k=2, dims=(0, 1))

    return alpha_mask_grid

def read_dual_grid_voxel(filename: str, target_resolution:int) -> torch.Tensor:
    match = re.search(r"dual_grid_(\d+)", filename)
    if match is None:
        raise ValueError(f"Could not parse dual-grid resolution from filename: {filename}")
    file_resolution = int(match.group(1))
    downsample_ratio = file_resolution // target_resolution
    coord, attr = vxz.read_vxz(filename)
    if downsample_ratio > 1:
        occupancy_grid = coords_to_occupancy_grid(coord, file_resolution).unsqueeze(0)
        occupancy_grid = torch.nn.functional.max_pool3d(occupancy_grid.float(), downsample_ratio, downsample_ratio, 0) >= 0.5
        coord = occupancy_grid_to_coords(occupancy_grid[0])
    return coord

def save_point_cloud(coords: torch.Tensor, filename: str):
    assert coords.ndim == 2, f"Expected 2D coords (n, 3), got {coords.ndim}D coords"
    if coords.shape[1] == 4:
        # remove batch feature if it exists
        # print(f" Warning: save_point_cloud() coords includes batch dimension. Saving all points in all batches.")
        coords = coords[:, 1:]

    points = coords.float()
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points.cpu().numpy())
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    o3d.io.write_point_cloud(filename, pcd)

def load_point_cloud(filename: str) -> torch.Tensor:
    pcd = o3d.io.read_point_cloud(filename)
    points = np.asarray(pcd.points)
    coords = torch.from_numpy(points).int()
    return coords

def save_image_sequence(img_batch: torch.Tensor, output_dir: str, filename_prefix: str):
    for i in range(img_batch.shape[0]):
        vis_img = img_batch[i].permute(1, 2, 0).cpu().numpy()
        filename = f"{filename_prefix}_{i}.png"
        imageio.imwrite(os.path.join(output_dir, filename), (vis_img * 255).astype('uint8'))

def save_latent_state(file_path: str, shape_slat: SparseTensor, tex_slat: SparseTensor, res: int):
    shape_slat_feats = shape_slat.feats.cpu().numpy()
    shape_coords = shape_slat.coords.cpu().numpy()
    tex_slat_feats = tex_slat.feats.cpu().numpy()
    np.savez_compressed(file_path,
                        shape_slat_feats=shape_slat_feats,
                        shape_coords=shape_coords,
                        tex_slat_feats=tex_slat_feats,
                        res=np.array(res)
                        )

def load_latent_state(file_path: str) -> dict:
    with np.load(file_path) as np_file:
        shape_slat_feats = np_file['shape_slat_feats']
        shape_coords = np_file['shape_coords']
        tex_slat_feats = np_file['tex_slat_feats']
        res = np_file['res'].item()

    shape_slat = SparseTensor(
        feats=torch.from_numpy(shape_slat_feats).cuda(),
        coords=torch.from_numpy(shape_coords).cuda(),
    )
    tex_slat = shape_slat.replace(torch.from_numpy(tex_slat_feats).cuda())

    result = {
        'shape_slat': shape_slat,
        'tex_slat': tex_slat,
        'res': res,
    }

    return result

def get_eval_metrics(pred_coords: torch.Tensor, gt_coords: Tensor, grid_size:int = 32, find_best_orientation=False, orientation_method='fscore') -> dict:
    from sampling_mod.utils.metrics_utils import calculate_chamfer_distance, calculate_fscore, calculate_iou   # local import: avoids circular import
    gt_rot = (0,0,0)
    if find_best_orientation:
        if orientation_method == 'fscore':
            gt_rot, oriented_grid = find_best_fit_orientation_fd(coords_to_occupancy_grid(gt_coords, grid_size), coords_to_occupancy_grid(pred_coords, grid_size), margin=0)
        elif orientation_method == 'cd':
            gt_rot, oriented_grid = find_best_fit_orientation_cd(coords_to_occupancy_grid(gt_coords, grid_size), coords_to_occupancy_grid(pred_coords, grid_size), margin=0)
        elif orientation_method == 'iou':
            gt_rot, oriented_grid = find_best_fit_orientation_iou(coords_to_occupancy_grid(gt_coords, grid_size), coords_to_occupancy_grid(pred_coords, grid_size), margin=0)
        else:
            raise ValueError(f"Invalid orientation method: {orientation_method}")
        gt_coords = occupancy_grid_to_coords(oriented_grid)

    chamfer_dist = calculate_chamfer_distance(gt_coords, pred_coords)
    fscore = calculate_fscore(gt_coords, pred_coords, grid_size=grid_size)
    iou = calculate_iou(coords_to_occupancy_grid(gt_coords, grid_size), coords_to_occupancy_grid(pred_coords, grid_size))
    return {
        'chamfer_dist': chamfer_dist,
        'fscore': fscore,
        'iou': iou,
        # 'cd_old': cd_old,
        'gt_rotation': gt_rot,
    }

def rotate_grid(yaw_k: int, pitch_k: int, roll_k: int, grid: torch.Tensor) -> torch.Tensor:
    assert grid.ndim == 3, f"Expected a 3D tensor, got {grid.shape}"
    grid = torch.rot90(grid, k=yaw_k, dims=(0, 1))
    grid = torch.rot90(grid, k=pitch_k, dims=(1, 2))
    grid = torch.rot90(grid, k=roll_k, dims=(2, 0))
    return grid

def rotate_latent(yaw_k: int, pitch_k: int, roll_k: int, grid: torch.Tensor) -> torch.Tensor:
    assert grid.ndim == 4, f"Expected a 4D tensor, got {grid.shape}"
    grid = torch.rot90(grid, k=yaw_k, dims=(1, 2))
    grid = torch.rot90(grid, k=pitch_k, dims=(2, 3))
    grid = torch.rot90(grid, k=roll_k, dims=(3, 1))
    return grid

def get_all_orientations() -> list[tuple[int, int, int]]:
    """
    Returns all possible orientations of a 3D grid by applying yaw, pitch, and roll rotations
     (without the redundancy you would get by just taking every combination of yaw, pitch, and roll).
    """
    return [
        (0, 0, 0),
        (1, 0, 0),
        (2, 0, 0),
        (3, 0, 0),
        (0, 0, 1),
        (1, 0, 1),
        (2, 0, 1),
        (3, 0, 1),
        (0, 0, 2),
        (1, 0, 2),
        (2, 0, 2),
        (3, 0, 2),
        (0, 0, 3),
        (1, 0, 3),
        (2, 0, 3),
        (3, 0, 3),
        (0, 1, 0),
        (0, 1, 1),
        (0, 1, 2),
        (0, 1, 3),
        (0, 3, 0),
        (0, 3, 1),
        (0, 3, 2),
        (0, 3, 3),
    ]

def find_best_fit_orientation(rotatable_grid: torch.Tensor, fixed_grid: Tensor, turntable_only: bool = False, for_eval_metrics: bool = False) -> tuple[tuple[int,int,int], torch.Tensor]:
    by_iou = find_best_fit_orientation_iou(rotatable_grid, fixed_grid, turntable_only, margin=0.05 if not for_eval_metrics else 0)
    by_cd = find_best_fit_orientation_cd(rotatable_grid, fixed_grid, turntable_only, margin=0.5 if not for_eval_metrics else 0)

    if for_eval_metrics:
        return by_cd

    # if both iou and cd agree on a rotation, use it. Otherwise, orientation isn't clear so return the original unrotated grid.
    if by_iou[0] == by_cd[0]:
        return by_iou
    else:
        return (0,0,0), rotatable_grid

def find_best_fit_orientation_iou(rotatable_grid: torch.Tensor, fixed_grid: Tensor, turntable_only: bool = False, margin = 0.05) -> tuple[tuple[int,int,int], torch.Tensor]:
    """ Uses IOU """

    assert rotatable_grid.ndim == 3
    assert fixed_grid.ndim == 3

    original_fit = voxel_iou(rotatable_grid, fixed_grid).item()
    best_fit = 0
    best_orientation = (0,0,0)
    best_grid: torch.Tensor = None

    orientations = get_all_orientations()
    if turntable_only:
        orientations = orientations[:4]
    for yaw_k, pitch_k, roll_k in orientations:
        rotated = rotate_grid(yaw_k, pitch_k, roll_k, rotatable_grid)
        fit = voxel_iou(rotated, fixed_grid).item()
        if fit > best_fit and fit > (original_fit + margin):
            best_fit = fit
            best_orientation = (yaw_k, pitch_k, roll_k)
            best_grid = rotated

    if best_orientation == (0,0,0) and best_grid is None:
        best_grid = rotatable_grid

    return best_orientation, best_grid

def find_best_fit_orientation_cd(rotatable_grid: torch.Tensor, fixed_grid: Tensor, turntable_only: bool = False, margin = 0.5) -> tuple[tuple[int,int,int], torch.Tensor]:
    """ Uses chamfer distance """
    from sampling_mod.utils.metrics_utils import calculate_chamfer_distance
    assert rotatable_grid.ndim == 3
    assert fixed_grid.ndim == 3

    fixed_coords = occupancy_grid_to_coords(fixed_grid)

    original_fit = calculate_chamfer_distance(occupancy_grid_to_coords(rotatable_grid), fixed_coords)
    best_fit = math.inf
    best_orientation: tuple[int,int,int] = (0,0,0)
    best_grid: torch.Tensor = None

    orientations = get_all_orientations()
    if turntable_only:
        orientations = orientations[:4]

    for yaw_k, pitch_k, roll_k in orientations:
        rotated = rotate_grid(yaw_k, pitch_k, roll_k, rotatable_grid)
        rotated_coords = occupancy_grid_to_coords(rotated)
        fit = calculate_chamfer_distance(rotated_coords, fixed_coords)
        if fit < best_fit and fit < (original_fit - margin):
            best_fit = fit
            best_orientation = (yaw_k, pitch_k, roll_k)
            best_grid = rotated

    if best_orientation == (0,0,0) and best_grid is None:
        best_grid = rotatable_grid

    return best_orientation, best_grid

def find_best_fit_orientation_fd(rotatable_grid: torch.Tensor, fixed_grid: Tensor, turntable_only: bool = False, margin = 0.1) -> tuple[tuple[int,int,int], torch.Tensor]:
    """ Uses f-score """
    from sampling_mod.utils.metrics_utils import calculate_fscore
    assert rotatable_grid.ndim == 3
    assert fixed_grid.ndim == 3

    fixed_coords = occupancy_grid_to_coords(fixed_grid)

    original_fit = calculate_fscore(occupancy_grid_to_coords(rotatable_grid), fixed_coords)
    best_fit = 0
    best_orientation: tuple[int, int, int] = (0, 0, 0)
    best_grid: torch.Tensor = None

    orientations = get_all_orientations()
    if turntable_only:
        orientations = orientations[:4]

    for yaw_k, pitch_k, roll_k in orientations:
        rotated = rotate_grid(yaw_k, pitch_k, roll_k, rotatable_grid)
        rotated_coords = occupancy_grid_to_coords(rotated)
        fit = calculate_fscore(rotated_coords, fixed_coords)
        if fit > best_fit and fit > (original_fit + margin):
            best_fit = fit
            best_orientation = (yaw_k, pitch_k, roll_k)
            best_grid = rotated

    if best_orientation == (0,0,0) and best_grid is None:
        best_grid = rotatable_grid

    return best_orientation, best_grid

def find_best_fit_orientation_coords(rotatable_coords: torch.Tensor, fixed_coords: Tensor, grid_size: int) -> tuple[int, torch.Tensor]:
    """
    Returns:
        0 = no rotation, 1 = 90 degrees, 2 = 180 degrees, 3 = 270 degrees - based on using torch.rot90()
    """
    from sampling_mod.utils.metrics_utils import calculate_chamfer_distance

    assert fixed_coords.shape[1] == 3
    assert rotatable_coords.shape[1] == 3

    rotatable_grid = coords_to_occupancy_grid(rotatable_coords, grid_size)

    fitness = []
    rotated_coords = []
    for k in range(4):
        rotated = torch.rot90(rotatable_grid, k=k, dims=(0, 1))
        rotated_c = occupancy_grid_to_coords(rotated)
        dist = calculate_chamfer_distance(fixed_coords, rotated_c)
        fitness.append(dist)
        rotated_coords.append(rotated_c)

    best_rot_k = np.argmin(fitness).item()
    best_rot_coords = rotated_coords[best_rot_k]

    return best_rot_k, best_rot_coords
