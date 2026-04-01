from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "script" / "sbatch_droid_object_5000_short.sh"


def test_sbatch_script_exports_repo_root_on_pythonpath() -> None:
    text = SCRIPT_PATH.read_text()

    assert 'export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"' in text


def test_sbatch_script_generated_wrapper_inserts_root_dir_into_sys_path() -> None:
    text = SCRIPT_PATH.read_text()

    assert "import sys" in text
    assert 'sys.path.insert(0, os.environ["ROOT_DIR"])' in text
