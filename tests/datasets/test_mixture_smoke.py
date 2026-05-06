from lerobot.datasets.mixture.config import MixtureDatasetSpec, MixtureStageSpec
from lerobot.datasets.mixture.factory import build_mixture_dataset


def test_mixture_smoke() -> None:
    spec = MixtureStageSpec(
        stage_name='stage1',
        datasets=[
            MixtureDatasetSpec(
                name='dummy',
                dataset_paths=['/tmp/ds_a'],
                embodiment_tag='so100',
                mix_ratio=1.0,
            )
        ],
    )
    ds = build_mixture_dataset(spec)
    assert ds.stage_spec.stage_name == 'stage1'
