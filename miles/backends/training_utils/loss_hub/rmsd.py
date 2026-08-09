import torch


def compute_topk_reverse_kl(
    *,
    student_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if student_log_probs.shape != teacher_log_probs.shape:
        raise ValueError(f"RMSD student and teacher log probabilities must have matching [response, top_k] shapes, got student={tuple(student_log_probs.shape)} and teacher={tuple(teacher_log_probs.shape)}.")
    if student_log_probs.ndim != 2 or student_log_probs.shape[-1] < 2:
        raise ValueError(f"RMSD log probabilities must have shape [response, top_k>=2], got {tuple(student_log_probs.shape)}.")
    if not torch.isfinite(student_log_probs).all():
        raise ValueError("RMSD student log probabilities contain non-finite values.")
    if not torch.isfinite(teacher_log_probs).all():
        raise ValueError("RMSD teacher log probabilities contain non-finite values.")

    student_probabilities = student_log_probs.exp()
    contributions = student_probabilities * (student_log_probs - teacher_log_probs.detach())
    return contributions.sum(dim=-1), student_probabilities.sum(dim=-1)
