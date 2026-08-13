import hashlib
import json
from pathlib import Path

import torch


DEFAULT_PARAMETER_SUFFIXES = (
    "layers.0.input_layernorm.weight",
    "layers.0.mlp.down_proj.weight",
)


def _tensor_digest(tensor: torch.Tensor) -> str:
    value = tensor.detach()
    if hasattr(value, "to_local"):
        value = value.to_local()
    payload = value.float().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(payload).hexdigest()


def parameter_digests(
    model: torch.nn.Module,
    *,
    suffixes: tuple[str, ...] = DEFAULT_PARAMETER_SUFFIXES,
) -> dict[str, str]:
    named = dict(model.named_parameters())
    result: dict[str, str] = {}
    for suffix in suffixes:
        matches = [name for name in named if name.endswith(suffix)]
        if len(matches) != 1:
            raise ValueError(f"expected one parameter ending in {suffix!r}, found {matches}")
        name = matches[0]
        result[name] = _tensor_digest(named[name])
    return result


def forward_observation(
    *,
    logits: torch.Tensor,
    tokens: list[torch.Tensor],
    total_lengths: list[int],
    response_lengths: list[int],
    loss_masks: list[torch.Tensor],
) -> dict[str, object]:
    if logits.shape[0] != 1:
        raise ValueError("CI forward evidence requires THD logits")
    flat_logits = logits.squeeze(0)
    selected_log_probs: list[float] = []
    selected_token_ids: list[int] = []
    selected_logits: list[torch.Tensor] = []
    end = 0
    for sample_tokens, total_length, response_length, loss_mask in zip(
        tokens, total_lengths, response_lengths, loss_masks, strict=True
    ):
        end += total_length
        start = end - response_length
        response_logits = flat_logits[start - 1 : end - 1].float()
        response_targets = sample_tokens[-response_length:]
        selected = loss_mask.bool()
        if selected.numel() != response_length or not selected.any():
            raise ValueError("CI forward evidence requires a nonempty response loss mask")
        log_probs = torch.log_softmax(response_logits[selected], dim=-1)
        selected_logits.append(response_logits[selected])
        targets = response_targets[selected]
        target_log_probs = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        selected_log_probs.extend(float(value) for value in target_log_probs.detach().cpu())
        selected_token_ids.extend(int(value) for value in targets.detach().cpu())
    return {
        "logits_sha256": _tensor_digest(torch.cat(selected_logits)),
        "masked_loss": -sum(selected_log_probs) / len(selected_log_probs),
        "target_log_probs": selected_log_probs,
        "target_token_ids": selected_token_ids,
    }


def append_evidence(path: Path, *, event: str, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    record = json.dumps(
        {"event": event, "payload": payload},
        separators=(",", ":"),
        sort_keys=True,
    )
    with path.open("a") as handle:
        handle.write(record + "\n")
