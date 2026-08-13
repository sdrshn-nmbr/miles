from argparse import Namespace

from miles.ray.rollout.train_data_conversion import split_train_data_by_dp_raw


def test_training_metadata_follows_its_sample_into_the_dp_shard() -> None:
    args = Namespace(balance_data=False, multi_lora_n_adapters=0)
    data = {
        "tokens": [[1], [2]],
        "metadata": [{"example_id": "a"}, {"example_id": "b"}],
    }

    shards = split_train_data_by_dp_raw(args, data, dp_size=2)

    assert shards[0]["metadata"] == [{"example_id": "a"}]
    assert shards[1]["metadata"] == [{"example_id": "b"}]
