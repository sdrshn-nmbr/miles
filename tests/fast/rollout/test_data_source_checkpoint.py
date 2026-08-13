from argparse import Namespace

import torch

from miles.rollout.data_source import RolloutDataSource


def test_checkpoint_uses_state_captured_for_the_trained_rollout(tmp_path) -> None:
    source = RolloutDataSource.__new__(RolloutDataSource)
    source.args = Namespace(rollout_global_dataset=True, save=str(tmp_path))
    source.sample_offset = 1
    source.epoch_id = 0
    source.sample_group_index = 1
    source.sample_index = 1
    source.metadata = {}
    source._captured_states = {}
    source.capture(0)

    source.sample_offset = 2
    source.sample_group_index = 2
    source.sample_index = 2
    source.save(0)

    state = torch.load(tmp_path / "rollout/global_dataset_state_dict_0.pt", weights_only=False)
    assert state["sample_offset"] == 1
    assert state["sample_group_index"] == 1
    assert state["sample_index"] == 1
