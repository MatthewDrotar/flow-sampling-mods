# Multi-view Flow Sampling for TRELLIS.2 and Evaluation Experiments

This repo contains the code from my M.Sc. thesis: [*Improving Consistency in Generated 3D Assets From Hand-Drawn Sketches for Rapid Game Prototyping and Development*](https://harvest.usask.ca/items/ba835e9a-4b82-461f-9089-0573e3351330).

Consistency is improved by modifying the TRELLIS.2 sparse-structure sampler to support multiple input images from multiple viewpoints and silhouette mask constraints, providing better creative control over the generated 3D output.
The evaluation experiments are performed on a synthetic dataset created to simulate the appearance of hand-drawn sketches that might be used as reference art for 3D modelling.

## Projects

| Folder | Description |
|---|---|
| [`trellis2_mod/`](trellis2_mod/) | A modified sparse-structure sampler for [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) that adds multi-view image conditioning and silhouette mask constraints. |
| `dataset_tools/` | The Stylization Dataset Tools (a Unity Engine project) used to render the sketch image dataset. *Coming soon.* |

See the README in each folder for setup and usage.

## Cloning

Some projects include git submodules, so clone with:

```bash
git clone --recurse-submodules https://github.com/MatthewDrotar/flow-sampling-mods.git
```

## License

Each folder has its own license. See the `LICENSE` file in each project folder.
