from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "script" / "sbatch_droid_infer_8gpu.sh"


def test_infer_sbatch_script_exists_and_exports_pythonpath() -> None:
    text = SCRIPT_PATH.read_text()

    assert 'export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"' in text


def test_infer_sbatch_script_launches_eight_single_gpu_servers() -> None:
    text = SCRIPT_PATH.read_text()

    assert 'for gpu_id in $(seq 0 7)' in text
    assert 'CUDA_VISIBLE_DEVICES="${gpu_id}"' in text
    assert 'NGPU=1' in text
    assert 'bash script/run_launch_va_server_sync.sh' in text


def test_infer_sbatch_script_assigns_unique_ports_and_health_checks() -> None:
    text = SCRIPT_PATH.read_text()

    assert 'port=$((BASE_PORT + gpu_id))' in text
    assert 'master_port=$((BASE_MASTER_PORT + gpu_id))' in text
    assert '/healthz' in text
    assert 'HEALTHY_PORTS' in text
