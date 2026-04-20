from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "script" / "run_launch_va_server_sync.sh"


def test_run_launch_script_forwards_port_to_server() -> None:
    text = SCRIPT_PATH.read_text()

    assert "port=${PORT}" in text
    assert "--port ${PORT}" in text or "--port ${port}" in text
