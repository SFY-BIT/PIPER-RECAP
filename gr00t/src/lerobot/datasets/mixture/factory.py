from .config import MixtureStageSpec, SamplerConfig
from .mixture_dataset import MixtureDataset
from .single_dataset import SingleDataset


def build_mixture_dataset(
    stage_spec: MixtureStageSpec,
    sampler_cfg: SamplerConfig | None = None,
) -> MixtureDataset:
    """Build a local V3 mixture dataset instance.

    Weight rule:
    - Expand all dataset_paths into concrete datasets.
    - Within each group, split group mix_ratio by relative frame count.
      weight_i = group_mix_ratio * (frames_i / sum_frames_in_group)
    """
    all_datasets: list[SingleDataset] = []
    all_weights: list[float] = []
    expanded_specs = []

    for group in stage_spec.datasets:
        datasets_in_group = [SingleDataset(p, group.embodiment_tag) for p in group.dataset_paths]
        total = float(sum(ds.total_frames for ds in datasets_in_group))

        for ds in datasets_in_group:
            relative = float(ds.total_frames) / total if total > 0 else 0.0
            all_datasets.append(ds)
            all_weights.append(group.mix_ratio * relative)

            expanded_specs.append(
                type(group)(
                    name=group.name,
                    dataset_paths=[str(ds.dataset_path)],
                    embodiment_tag=group.embodiment_tag,
                    mix_ratio=group.mix_ratio,
                )
            )

    expanded_stage = MixtureStageSpec(stage_name=stage_spec.stage_name, datasets=expanded_specs)

    return MixtureDataset(
        stage_spec=expanded_stage,
        datasets=all_datasets,
        base_weights=all_weights,
        sampler_cfg=sampler_cfg,
    )
