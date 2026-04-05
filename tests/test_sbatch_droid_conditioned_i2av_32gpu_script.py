from pathlib import Path


SCRIPT_PATH = (
    Path(__file__).resolve().parents[1]
    / "script"
    / "sbatch_droid_conditioned_i2av_full_32gpu.sh"
)


def test_multi_node_i2av_script_launches_one_worker_per_gpu_via_srun() -> None:
    text = SCRIPT_PATH.read_text()

    assert '--nodes="${SLURM_NNODES}"' in text
    assert '--ntasks="${NUM_WORKERS}"' in text
    assert '--ntasks-per-node="${GPUS_PER_NODE}"' in text
    assert 'CUDA_VISIBLE_DEVICES="${SLURM_LOCALID}"' in text
    assert '--worker-index "${SLURM_PROCID}"' in text
    assert '--num-workers "${NUM_WORKERS}"' in text


def test_multi_node_i2av_script_defaults_to_closed_loop_predicted_state() -> None:
    text = SCRIPT_PATH.read_text()

    assert 'CONFIG_NAME="${CONFIG_NAME:-droid_arm_i2av}"' in text
    assert 'STATE_SOURCE="${STATE_SOURCE:-predicted}"' in text
    assert '--state-source "${STATE_SOURCE}"' in text
