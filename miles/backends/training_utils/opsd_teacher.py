import torch
import torch.distributed as dist

from miles.backends.training_utils.cp_utils import all_gather_with_cp, slice_log_prob_with_cp
from miles.backends.training_utils.loss_hub.logit_processors import get_responses
from miles.backends.training_utils.parallel import get_parallel_state


def select_global_top_k(
    *,
    logits: torch.Tensor,
    top_k: int,
    vocab_size: int,
    process_group: dist.ProcessGroup | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if logits.ndim != 2:
        raise ValueError(f"OPSD teacher logits must have shape [response, vocab], got {tuple(logits.shape)}.")
    if top_k < 2 or top_k > vocab_size:
        raise ValueError(f"OPSD teacher top-k must be in [2, {vocab_size}], got {top_k}.")

    world_size = dist.get_world_size(process_group) if process_group is not None else 1
    rank = dist.get_rank(process_group) if process_group is not None else 0
    local_vocab_size = logits.shape[-1]
    if local_vocab_size * world_size < vocab_size:
        raise ValueError(
            f"OPSD teacher padded vocabulary has {local_vocab_size * world_size} entries, "
            f"smaller than vocab_size={vocab_size}."
        )

    local_candidate_count = min(top_k, local_vocab_size)
    local_ids = torch.arange(
        rank * local_vocab_size,
        (rank + 1) * local_vocab_size,
        device=logits.device,
        dtype=torch.long,
    )
    valid_logits = logits.float().masked_fill(local_ids.unsqueeze(0) >= vocab_size, float("-inf"))
    local_scores, local_indices = torch.topk(valid_logits, k=local_candidate_count, dim=-1)
    local_token_ids = local_indices + rank * local_vocab_size

    if world_size == 1:
        candidate_scores = local_scores
        candidate_ids = local_token_ids
    else:
        gathered_scores = [torch.empty_like(local_scores) for _ in range(world_size)]
        gathered_ids = [torch.empty_like(local_token_ids) for _ in range(world_size)]
        dist.all_gather(gathered_scores, local_scores, group=process_group)
        dist.all_gather(gathered_ids, local_token_ids, group=process_group)
        candidate_scores = torch.cat(gathered_scores, dim=-1)
        candidate_ids = torch.cat(gathered_ids, dim=-1)

    top_scores, candidate_indices = torch.topk(candidate_scores, k=top_k, dim=-1)
    top_ids = torch.gather(candidate_ids, dim=-1, index=candidate_indices)
    return top_scores, top_ids


def realign_teacher_support_to_student_cp(
    *,
    teacher_token_ids: list[torch.Tensor],
    teacher_scores: list[torch.Tensor],
    teacher_total_lengths: list[int],
    student_total_lengths: list[int],
    response_lengths: list[int],
    qkv_format: str,
    teacher_max_seq_lens: list[int] | None = None,
    student_max_seq_lens: list[int] | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    def realign(tensors: list[torch.Tensor]) -> list[torch.Tensor]:
        aligned = []
        for index, (tensor, teacher_length, student_length, response_length) in enumerate(
            zip(
                tensors,
                teacher_total_lengths,
                student_total_lengths,
                response_lengths,
                strict=True,
            )
        ):
            teacher_max_seq_len = teacher_max_seq_lens[index] if teacher_max_seq_lens is not None else None
            student_max_seq_len = student_max_seq_lens[index] if student_max_seq_lens is not None else None
            full_tensor = all_gather_with_cp(
                tensor,
                teacher_length,
                response_length,
                qkv_format,
                teacher_max_seq_len,
            )
            aligned.append(
                slice_log_prob_with_cp(
                    full_tensor,
                    student_length,
                    response_length,
                    qkv_format,
                    student_max_seq_len,
                )
            )
        return aligned

    return realign(teacher_token_ids), realign(teacher_scores)


def get_opsd_teacher_support(
    logits: torch.Tensor,
    *,
    args,
    unconcat_tokens: list[torch.Tensor],
    teacher_total_lengths: list[int],
    student_total_lengths: list[int],
    response_lengths: list[int],
    teacher_max_seq_lens: list[int] | None = None,
    student_max_seq_lens: list[int] | None = None,
) -> dict[str, list[torch.Tensor]]:
    parallel_state = get_parallel_state()
    teacher_ids = []
    teacher_scores = []
    for response_logits, _ in get_responses(
        logits,
        args=args,
        unconcat_tokens=unconcat_tokens,
        total_lengths=teacher_total_lengths,
        response_lengths=response_lengths,
        max_seq_lens=teacher_max_seq_lens,
    ):
        scores, token_ids = select_global_top_k(
            logits=response_logits.detach(),
            top_k=args.opsd_teacher_top_k,
            vocab_size=args.vocab_size,
            process_group=parallel_state.tp.group,
        )
        teacher_ids.append(token_ids)
        teacher_scores.append(scores)

    teacher_ids, teacher_scores = realign_teacher_support_to_student_cp(
        teacher_token_ids=teacher_ids,
        teacher_scores=teacher_scores,
        teacher_total_lengths=teacher_total_lengths,
        student_total_lengths=student_total_lengths,
        response_lengths=response_lengths,
        qkv_format=args.qkv_format,
        teacher_max_seq_lens=teacher_max_seq_lens,
        student_max_seq_lens=student_max_seq_lens,
    )
    return {
        "opsd_teacher_token_ids": teacher_ids,
        "opsd_teacher_scores": teacher_scores,
    }
