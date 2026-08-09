import argparse

import pytest
from tests.ci.ci_register import register_cpu_ci

from miles.utils.arguments import get_miles_extra_args_provider, miles_validate_args

register_cpu_ci(est_time=30, suite="stage-a-cpu")

REQUIRED_ARGS = ["--rollout-batch-size", "8", "--num-rollout", "1"]


class TestRMSDArguments:
    def _parse(self, extra):
        parser = argparse.ArgumentParser()
        get_miles_extra_args_provider()(parser)
        return parser.parse_args(extra + REQUIRED_ARGS)

    def _valid(self, *extra):
        return self._parse(
            [
                "--loss-type",
                "rmsd_loss",
                "--train-backend",
                "fsdp",
                "--disable-compute-advantages-and-returns",
                "--rmsd-teacher-url",
                "http://teacher/generate",
                "--label-key",
                "label",
                *extra,
            ]
        )

    def test_parses_paper_defaults(self):
        args = self._parse([])

        assert args.rmsd_selector == "judge"
        assert args.rmsd_top_k == 500
        assert args.rmsd_candidate_positions == 20
        assert args.rmsd_selected_positions == 5
        assert args.rmsd_judge_batch_size == 8
        assert args.rmsd_judge_batch_wait_ms == 10

    def test_accepts_complete_top_t_configuration_without_judge(self):
        args = self._valid("--rmsd-selector", "top_t")

        miles_validate_args(args)

        assert args.loss_type == "rmsd_loss"
        assert args.compute_advantages_and_returns is False

    def test_judge_selector_requires_url_and_token(self, monkeypatch):
        monkeypatch.delenv("RMSD_JUDGE_TOKEN", raising=False)
        args = self._valid("--rmsd-judge-url", "http://judge/v1/select")

        with pytest.raises(ValueError, match="RMSD_JUDGE_TOKEN"):
            miles_validate_args(args)

    @pytest.mark.parametrize(
        ("extra", "message"),
        [
            (["--train-backend", "megatron", "--rmsd-selector", "top_t"], "FSDP"),
            (["--rmsd-top-k", "1", "--rmsd-selector", "top_t"], "at least 2"),
            (["--rmsd-candidate-positions", "0", "--rmsd-selector", "top_t"], "positive"),
            (["--rmsd-candidate-positions", "21", "--rmsd-selector", "top_t"], "cannot exceed"),
            (["--rmsd-selected-positions", "6", "--rmsd-selector", "top_t"], "cannot exceed"),
            (["--rmsd-judge-batch-size", "9", "--rmsd-selector", "top_t"], "cannot exceed"),
            (
                ["--rmsd-candidate-positions", "3", "--rmsd-selected-positions", "4", "--rmsd-selector", "top_t"],
                "cannot exceed",
            ),
        ],
    )
    def test_rejects_invalid_configuration(self, extra, message):
        args = self._valid(*extra)

        with pytest.raises(ValueError, match=message):
            miles_validate_args(args)
