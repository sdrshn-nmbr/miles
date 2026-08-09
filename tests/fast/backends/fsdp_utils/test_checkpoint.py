import importlib.util
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed.checkpoint as dcp


_SPEC = importlib.util.spec_from_file_location(
    "fsdp_checkpoint_under_test",
    Path(__file__).parents[4] / "miles/backends/fsdp_utils/checkpoint.py",
)
assert _SPEC is not None and _SPEC.loader is not None
checkpoint = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(checkpoint)


class _PartiallyUsedModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.used = torch.nn.Linear(2, 2)
        self.unused = torch.nn.Linear(2, 2)

    def forward(self, inputs):
        return self.used(inputs)


def test_load_optimizer_allows_parameters_without_saved_state(tmp_path, monkeypatch):
    source_model = _PartiallyUsedModel()
    source_optimizer = torch.optim.AdamW(source_model.parameters())
    source_model(torch.ones(1, 2)).sum().backward()
    source_optimizer.step()

    checkpoint_dir = tmp_path / "iter_0000001"
    dcp.save(
        {"model_state": checkpoint.ModelState(source_model)},
        checkpoint_id=checkpoint_dir / "model",
        no_dist=True,
    )
    dcp.save(
        {"optim_state": checkpoint.OptimizerState(source_model, source_optimizer)},
        checkpoint_id=checkpoint_dir / "optimizer",
        no_dist=True,
    )
    (tmp_path / "latest_checkpointed_iteration.txt").write_text("1")

    target_model = _PartiallyUsedModel()
    target_optimizer = torch.optim.AdamW(target_model.parameters())
    actor = SimpleNamespace(
        args=SimpleNamespace(load=str(tmp_path), ckpt_step=None, no_load_optim=False),
        model=target_model,
        optimizer=target_optimizer,
    )
    monkeypatch.setattr(checkpoint.dist, "barrier", lambda: None)

    payload = checkpoint.load(actor)

    assert payload is not None
    assert payload["iteration"] == 1
    assert target_optimizer.state[target_model.used.weight]["step"] == 1
    assert target_optimizer.state[target_model.unused.weight] == {}
