import itertools
import os
import random

import pandas as pd

from sampling_mod.experiment_types import ExperimentInputs


class PrerenderedDataset:
    def __init__(self,
                 trellis_dataset_basepath: str,
                 prerendered_dataset_basepath: str,
                 ):
        super().__init__()
        if trellis_dataset_basepath is None or not os.path.exists(trellis_dataset_basepath):
            raise ValueError(f"trellis_dataset_basepath cannot be None and must exist: {trellis_dataset_basepath}")
        if prerendered_dataset_basepath is None or not os.path.exists(prerendered_dataset_basepath):
            raise ValueError(f"prerendered_dataset_basepath cannot be None and must exist: {prerendered_dataset_basepath}")
        self.trellis_dataset_basepath = trellis_dataset_basepath
        self.prerendered_dataset_basepath = prerendered_dataset_basepath
        self.metadata: pd.DataFrame = pd.read_csv(os.path.join(trellis_dataset_basepath, 'metadata.csv'))

    def get_experiment_inputs(self, samples: list[dict], dataset_basepath: str, rendered_basepath: str) -> list[ExperimentInputs]:
        exp_inputs: list[ExperimentInputs] = []
        for sample in samples:
            sample_id = sample['file_identifier']
            sample_subdir = os.path.splitext(os.path.basename(sample_id))[0]
            front_path = self.get_prerendered_input_image_path(sample_subdir, 0, rendered_basepath)
            side_path = self.get_prerendered_input_image_path(sample_subdir, 1, rendered_basepath)
            voxel_path = os.path.join(dataset_basepath, "dual_grid_256", f"{sample['sha256']}.vxz")
            experiment_inputs = ExperimentInputs(
                original_front_path=front_path,
                original_side_path=side_path,
                front_path=front_path,
                side_path=side_path,
                voxel_path=voxel_path,
                sample_subdir=sample_subdir,
                sample_sha256=sample['sha256'],
            )
            exp_inputs.append(experiment_inputs)
        return exp_inputs

    def batch_experiment_inputs(self, experiment_inputs: list[ExperimentInputs], batch_size: int) -> list[list[ExperimentInputs]]:
        batches = [list(batch) for batch in itertools.batched(experiment_inputs, batch_size)]
        return batches

    def get_prerendered_input_image_path(self, sample_name: str, view_number: int, rendered_basepath: str | None = None) -> str:
        # Prerendered images are stored as <rendered_basepath>/<sample_name>/<view_number:03>.png
        if rendered_basepath is None:
            rendered_basepath = self.prerendered_dataset_basepath
        return os.path.join(rendered_basepath, sample_name, f"{view_number:03}.png")

    def get_trellis_pbr_mesh_path(self, sample: ExperimentInputs) -> str:
        pbr_path = os.path.join(self.trellis_dataset_basepath, "pbr_dumps", f"{sample.sample_sha256}.pickle")
        return pbr_path

    def get_toys4k_experiment_inputs(self, limit: int = 0, target_sample_ids: list[str] | None = None) -> list[ExperimentInputs]:
        samples = self._get_toys4k_dataset_samples(limit, target_sample_ids)
        experiment_inputs = self.get_experiment_inputs(samples, self.trellis_dataset_basepath, self.prerendered_dataset_basepath)
        return experiment_inputs

    def get_toys4k_experiment_inputs_batched(self, limit: int = 0, target_sample_ids: list[str] | None = None, batch_size: int = 1) -> list[list[ExperimentInputs]]:
        experiment_inputs = self.get_toys4k_experiment_inputs(limit, target_sample_ids)
        batches = self.batch_experiment_inputs(experiment_inputs, batch_size)
        return batches

    def _get_toys4k_dataset_samples(self, limit: int = 0, target_sample_ids: list[str] | None = None, seed=42) -> list[dict]:
        if target_sample_ids is not None:
            # convert any toys4k name-only entries to paths
            target_sample_ids = self._toys4k_sample_names_to_ids(target_sample_ids)
            target_sample_ids = self._toys4k_sample_categories_to_ids(target_sample_ids, self.metadata)
            samples_dict = [self.metadata.loc[self.metadata['file_identifier'] == sample_id].to_dict('records')[0] for sample_id in target_sample_ids]
        else:
            samples_dict = self.metadata.to_dict('records')
            random.Random(seed).shuffle(samples_dict)

        if limit > 0:
            samples_dict = samples_dict[:limit]

        return samples_dict

    def _toys4k_sample_names_to_ids(self, sample_names: list[str]) -> list[str]:
        result = []
        for sample_name in sample_names:
            if '/' in sample_name:
                # already a path
                result.append(sample_name)
            else:
                # convert sample name like 'cells_battery_003' into path like 'cells_battery/cells_battery_003/cells_battery_003.blend'
                # parse 'cells_battery_003' into 'cells_battery' and 'cells_battery'
                category = sample_name[:sample_name.rfind('_')]
                path = f"{category}/{sample_name}/{sample_name}.blend"
                result.append(path)
        return result

    def _toys4k_sample_categories_to_ids(self, sample_ids: list[str], metadata: pd.DataFrame) -> list[str]:
        # sample_categories[n] is like 'cells_battery/*'
        result = []
        for sample_id in sample_ids:
            if sample_id.endswith('/*'):
                category = sample_id.split('/*')[0]
                sample_ids = metadata[metadata['file_identifier'].str.startswith(category)].drop_duplicates()['file_identifier'].sort_values().tolist()
                result.extend(sample_ids)
            else:
                result.append(sample_id)

        # remove duplicates
        result = list(dict.fromkeys(result))
        return result
