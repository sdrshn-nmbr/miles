from __future__ import annotations

from tests.fast.utils.workers.process_supervisor.utils import _modes


class TestHappyPath:
    def test_every_copy_runs_to_completion_and_the_supervisor_exits_zero(self, launch_supervisor):
        """Each copy sees its own index, finishes with exit code 0, and the supervisor reports success."""
        run = launch_supervisor(
            num_subprocesses=3,
            child_args=["--mode", "exit", "--exit-code", "0", "--wait-for-reports", "3"],
        )

        reports = run.wait_for_children(3)

        assert run.wait_for_exit() == 0
        assert sorted(reports) == ["0", "1", "2"]
        assert _modes(reports) == {"0": "exit", "1": "exit", "2": "exit"}
