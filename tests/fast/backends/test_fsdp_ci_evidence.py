import json

import torch

from miles.backends.fsdp_utils.ci_evidence import (
    append_evidence,
    forward_observation,
    parameter_digests,
)


def test_parameter_digests_detect_selected_parameter_change() -> None:
    model = torch.nn.Sequential(torch.nn.Linear(2, 2, bias=False))

    before = parameter_digests(model, suffixes=("0.weight",))
    with torch.no_grad():
        model[0].weight[0, 0] += 1
    after = parameter_digests(model, suffixes=("0.weight",))

    assert before.keys() == after.keys()
    assert before != after


def test_forward_observation_uses_the_exact_response_target() -> None:
    logits = torch.zeros((1, 3, 5), dtype=torch.bfloat16)
    logits[0, 1, 3] = 2

    observation = forward_observation(
        logits=logits,
        tokens=[torch.tensor([1, 2, 3])],
        total_lengths=[3],
        response_lengths=[1],
        loss_masks=[torch.tensor([1])],
    )

    expected = torch.log_softmax(logits[0, 1].float(), dim=-1)[3]
    assert observation["target_token_ids"] == [3]
    assert observation["target_log_probs"] == [expected.item()]
    assert observation["masked_loss"] == -expected.item()


def test_append_evidence_writes_one_canonical_event(tmp_path) -> None:
    destination = tmp_path / "evidence.jsonl"

    append_evidence(destination, event="loaded", payload={"value": 1})

    assert json.loads(destination.read_text()) == {
        "event": "loaded",
        "payload": {"value": 1},
    }
