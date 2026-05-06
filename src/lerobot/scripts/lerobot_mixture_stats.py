"""Run a local mixture smoke check and print merged stats summary."""

from lerobot.datasets.mixture import (
    MixtureDatasetSpec,
    MixtureStageSpec,
    SamplerConfig,
    build_mixture_dataset,
)


def main() -> None:
    stage = MixtureStageSpec(
        stage_name="cup_record_mixture",
        datasets=[
            MixtureDatasetSpec(
                name="cup_hil",
                dataset_paths=["/mnt/hdd/sfy/piper_pi0.5_pick_cup_valuetest_hil"],
                embodiment_tag="so100",
                mix_ratio=1.0,
            ),
            MixtureDatasetSpec(
                name="record",
                dataset_paths=["/mnt/hdd/sfy/record"],
                embodiment_tag="so100",
                mix_ratio=1.0,
            ),
        ],
    )

    mixture = build_mixture_dataset(stage, sampler_cfg=SamplerConfig(seed=7, num_samples_per_epoch=16))
    print(mixture.summary())
    for i in range(5):
        sample = mixture.sample()
        print(i, sample["_mixture_dataset_name"], sample["episode_index"], sample["frame_index"])


if __name__ == "__main__":
    main()
