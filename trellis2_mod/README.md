# TRELLIS.2 Multi-view Flow Sampler

Experiments with a modified sparse-structure sampler for [TRELLIS.2](https://github.com/microsoft/TRELLIS.2): multi-view image
conditioning and silhouette mask constraints during flow sampling.

TRELLIS.2 is included unmodified as a git submodule. The custom pipeline and sampler are located
in `sampling_mod/`.

The Stylization Dataset Tools used to create the sketch dataset will be added to this repo soon.

## Requirements

- Linux with an NVIDIA GPU (tested on an RTX 5090)
- CUDA Toolkit 13.x (tested with 13.1) and a C++ compiler (tested with gcc 11)
- A Hugging Face account with access to DINOv3 (see below)
- [uv](https://docs.astral.sh/uv/)


## Setup

### 1. Clone with submodules

```bash
git clone --recurse-submodules https://github.com/MatthewDrotar/flow-sampling-mods.git
cd flow-sampling-mods/trellis2_mod
```

If you already cloned without submodules, run `git submodule update --init --recursive`.

### 2. Set your GPU architecture and CUDA path

Several dependencies (flash-attn, nvdiffrast, cumesh, flex-gemm, o-voxel, ...)
are compiled from source. Their build settings are in `pyproject.toml` under
`[tool.uv.extra-build-variables]`, and default to an RTX 50-series GPU and CUDA 13.1.
Edit every entry in that table to match your machine:

| Variable | Set to |
|---|---|
| `CUDA_HOME` | Your CUDA Toolkit install, e.g. `/usr/local/cuda-13.1` |
| `TORCH_CUDA_ARCH_LIST` | Your GPU's compute capability, e.g. `8.6` (RTX 30), `8.9` (RTX 40), `9.0` (H100), `12.0` (RTX 50) |
| `FLASH_ATTN_CUDA_ARCHS` (flash-attn only) | `80` for RTX 30/40 and A100, `90` for H100, `120` for RTX 50 |
| `MAX_JOBS` (flash-attn only) | Parallel compile jobs. Lower it if the build runs out of memory. |

### 3. Install Environment

```bash
uv sync
```

The first run compiles the CUDA extensions and can take a long time.

### 4. Get access to DINOv3

TRELLIS.2 uses [`facebook/dinov3-vitl16-pretrain-lvd1689m`](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) as its image encoder. You must request access to it on its Hugging Face web page, then log in with:

```bash
uv run hf auth login
```

The model weights download automatically on first run.

## Datasets

The experiments need two datasets:

- **3D dataset (Toys4k).** Download and process it with the TRELLIS.2
  [data_toolkit](https://github.com/microsoft/TRELLIS.2/tree/main/data_toolkit)
  scripts (`TRELLIS.2/data_toolkit/`), following steps 2–5 of its README with
  `Toys4k` as the subset and `--resolution 256` for `dual_grid.py`. The
  resulting folder must contain `metadata.csv` and `dual_grid_256/`.
- **Prerendered sketch image dataset.** Generated from the 3D dataset using the Stylization Dataset Tools in `dataset_tools/` at the repository root (coming soon). Each sample has a
  folder `<sample_name>/` containing `000.png` (front view) and `001.png`
  (side view), with transparent backgrounds.

## Running the experiments

From `trellis2_mod/`:

```bash
uv run python run_experiments.py \
    --trellis_dataset_basepath /path/to/toys4k \
    --prerender_dataset_basepath /path/to/toys4k_prerender \
    --output_path /path/to/results
```

Instead of the flags, you can set the environment variables
`TRELLIS_DATASET_BASEPATH`, `PRERENDERED_DATASET_BASEPATH` and
`EXPERIMENT_OUTPUT_BASEPATH`.

This runs the experiment set from `get_thesis_experiments()` in
`sampling_mod/experiment_defs.py`. Each experiment writes per-sample point clouds
and `metrics.json` (F-score, Chamfer distance, IoU), plus a `metrics.csv` per
experiment and a combined `metrics_all.csv`. Samples that already have a
`metrics.json` are skipped, so an interrupted run can be resumed.

## License

MIT. See [LICENSE](LICENSE), which also includes a TRELLIS.2 license notice.
Dependencies and model weights (including TRELLIS.2, DINOv3 and nvdiffrast) are
covered by their own licenses.
