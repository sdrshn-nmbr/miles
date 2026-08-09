import pytest
import torch
import torch.nn.functional as F
from tests.ci.ci_register import register_cpu_ci
from tests.fast.backends.training_utils.loss.loss_test_utils import make_args, make_parallel_state

from miles.backends.training_utils.cp_utils import get_sum_of_sample_mean
from miles.backends.training_utils.loss_hub.losses import get_loss_function, rmsd_loss_function
from miles.backends.training_utils.loss_hub.rmsd import compute_topk_reverse_kl

register_cpu_ci(est_time=30, suite="stage-a-cpu")


def test_full_support_matches_exact_reverse_kl_and_gradient():
    student_logits = torch.tensor([[0.1, -0.2, 0.7]], dtype=torch.float64, requires_grad=True)
    teacher_logits = torch.tensor([[0.6, 0.3, -0.4]], dtype=torch.float64)
    student_log_probs = F.log_softmax(student_logits, dim=-1)
    teacher_log_probs = F.log_softmax(teacher_logits, dim=-1)

    actual, support_mass = compute_topk_reverse_kl(
        student_log_probs=student_log_probs,
        teacher_log_probs=teacher_log_probs,
    )
    expected = (student_log_probs.exp() * (student_log_probs - teacher_log_probs)).sum(dim=-1)

    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(support_mass, torch.ones_like(support_mass))
    actual.sum().backward(retain_graph=True)
    actual_gradient = student_logits.grad.clone()
    student_logits.grad = None
    expected.sum().backward()
    torch.testing.assert_close(actual_gradient, student_logits.grad)


def test_truncated_support_uses_absolute_student_probability_without_renormalizing():
    student_log_probs = torch.log(torch.tensor([[0.5, 0.2]]))
    teacher_log_probs = torch.log(torch.tensor([[0.25, 0.5]]))

    loss, support_mass = compute_topk_reverse_kl(
        student_log_probs=student_log_probs,
        teacher_log_probs=teacher_log_probs,
    )

    expected = 0.5 * torch.log(torch.tensor(2.0)) + 0.2 * torch.log(torch.tensor(0.4))
    torch.testing.assert_close(loss, expected.unsqueeze(0))
    torch.testing.assert_close(support_mass, torch.tensor([0.7]))


@pytest.mark.parametrize("field", ["student", "teacher"])
def test_non_finite_log_probs_fail_before_reduction(field):
    student = torch.tensor([[-0.2, -1.0]])
    teacher = torch.tensor([[-0.4, -0.8]])
    (student if field == "student" else teacher)[0, 0] = torch.nan

    with pytest.raises(ValueError, match=f"RMSD {field} log probabilities contain non-finite values"):
        compute_topk_reverse_kl(student_log_probs=student, teacher_log_probs=teacher)


def test_rmsd_loss_dispatches_and_normalizes_over_selected_positions():
    make_parallel_state()
    args = make_args(loss_type="rmsd_loss", vocab_size=4)
    logits = torch.tensor(
        [[[9.0, 9.0, 9.0, 9.0], [0.1, 0.2, 0.3, 0.4], [1.0, 2.0, 3.0, 4.0], [8.0, 8.0, 8.0, 8.0]]],
        requires_grad=True,
    )
    support_ids = torch.tensor([[3, 1], [0, 2]])
    teacher_log_probs = torch.tensor([[-0.7, -2.0], [-4.0, -1.0]])
    batch = {
        "unconcat_tokens": [torch.tensor([2, 1, 3, 0])],
        "response_lengths": [2],
        "total_lengths": [4],
        "loss_masks": [torch.tensor([1.0, 0.0])],
        "rmsd_teacher_token_ids": [support_ids],
        "rmsd_teacher_log_probs": [teacher_log_probs],
    }

    loss_function = get_loss_function(args)
    reducer = get_sum_of_sample_mean(
        batch["total_lengths"],
        batch["response_lengths"],
        batch["loss_masks"],
    )
    loss, metrics = loss_function(args, batch, logits, reducer)
    response_log_probs = F.log_softmax(logits[0, 1:3].float(), dim=-1)
    selected = response_log_probs.gather(-1, support_ids)
    expected = (selected.exp() * (selected - teacher_log_probs)).sum(dim=-1)[0]

    assert loss_function is rmsd_loss_function
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(metrics["loss"], expected)
    torch.testing.assert_close(metrics["rmsd_reverse_kl_topk"], expected)
    torch.testing.assert_close(metrics["rmsd_student_support_mass"], selected.exp().sum(dim=-1)[0])


def test_rmsd_loss_is_finite_with_no_selected_positions_and_preserves_gradient_path():
    make_parallel_state()
    args = make_args(loss_type="rmsd_loss", vocab_size=4)
    logits = torch.randn(1, 2, 4, requires_grad=True)
    batch = {
        "unconcat_tokens": [torch.tensor([1, 2])],
        "response_lengths": [0],
        "total_lengths": [2],
        "loss_masks": [torch.empty(0)],
        "rmsd_teacher_token_ids": [torch.empty((0, 2), dtype=torch.int64)],
        "rmsd_teacher_log_probs": [torch.empty((0, 2))],
    }

    loss, metrics = rmsd_loss_function(args, batch, logits, torch.mean)

    torch.testing.assert_close(loss, torch.tensor(0.0))
    assert all(torch.isfinite(value) for value in metrics.values())
    loss.backward()
    torch.testing.assert_close(logits.grad, torch.zeros_like(logits))
