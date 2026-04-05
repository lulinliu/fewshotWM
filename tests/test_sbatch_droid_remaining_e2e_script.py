from pathlib import Path


SCRIPT_PATH = (
    Path(__file__).resolve().parents[3]
    / "script"
    / "sbatch_droid_remaining_e2e.sh"
)


def test_extract_stage_sets_per_worker_cpu_budget() -> None:
    text = SCRIPT_PATH.read_text()

    assert 'EXTRACT_CPUS_PER_TASK="${EXTRACT_CPUS_PER_TASK:-$(( ' in text
    assert '--cpus-per-task="${EXTRACT_CPUS_PER_TASK}"' in text
