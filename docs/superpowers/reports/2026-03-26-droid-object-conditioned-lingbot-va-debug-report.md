# DROID Object-Conditioned LingBot-VA Debug Report

Date: 2026-03-26

## Goal

This work had two coupled goals:

1. Convert DROID-TACC episodes with real object masks from `lulin/fewshotWM/propose/outputs/.../masks/.../object/frame_*.png` into a LingBot-VA post-training dataset aligned with the LeRobot-style latent pipeline.
2. Add a past-only `object_clean` condition stream to LingBot-VA so object information becomes a causal, cacheable condition inside the shared self-attention backbone, with no fallback path.

The pretrained checkpoint used for final validation was:

- `/scratch/project/prj-02-phai-lab/lulin/fewshotWM/lingbotVA_base_ckpt`

The Python environment used for all verification was:

- `/scratch/project/prj-02-phai-lab/lulin/post`

## Data Alignment Work

### Raw data sources

- Raw DROID videos and episode data:
  - `/scratch/project/prj-02-phai-lab/lulin/droid_tacc`
- Object masks:
  - `/scratch/project/prj-02-phai-lab/lulin/fewshotWM/propose/outputs/.../masks/.../object/frame_*.png`

### Implemented conversion path

The conversion script now keeps only episodes that actually have object masks and writes a LingBot-VA-compatible dataset layout.

Primary implementation files:

- `wan_va/scripts/convert_droid_tacc_to_lerobot.py`
- `wan_va/dataset/droid_object_utils.py`

The conversion path does the following:

- enumerates DROID train/val episodes
- resolves mask-backed episodes only
- remaps DROID views into LingBot-VA camera semantics
  - selected exterior view -> `cam_high`
  - wrist view -> `cam_wrist`
- produces segmented `object_rgb_high`
- computes mask-backed `visibility` and `confidence`
- maps DROID actions into the 30-D LingBot-VA action format
- writes `meta/episodes.jsonl` with `action_config`
- writes object metadata for later latent attachment

### Real-data smoke artifact

To avoid debugging only on synthetic fixtures, I created and used a real converted smoke dataset from DROID episode `5000`:

- `/scratch/project/prj-02-phai-lab/lulin/tmp_droid_object_smoke_2349178/dataset`

This dataset includes:

- real converted videos
- LeRobot-style parquet episode data
- `meta/episodes.jsonl`
- `meta/object_condition.jsonl`
- `empty_emb.pt`
- manually prepared smoke latent files for `cam_high`, `cam_wrist`, and `object_rgb_high`

## Object Condition Integration

### Dataset and latent path

Primary implementation files:

- `wan_va/dataset/lerobot_latent_dataset.py`
- `wan_va/scripts/attach_object_condition_to_latents.py`

Implemented behavior:

- loads object latents from `latents/.../observation.images.object_rgb_high`
- attaches `visibility` and `confidence` directly into object latent `.pth` metadata
- rejects samples with missing object latent artifacts instead of silently falling back
- exposes `object_dict` to training with aligned frame IDs and compact high-cam layout

### Model path

Primary implementation file:

- `wan_va/modules/model.py`

Implemented behavior:

- adds `object_patch_embedding_mlp`
- packs object tokens as `feature + visibility + confidence`
- extends the shared sequence from 4 streams to 5 streams
  - `video_noisy`
  - `video_clean`
  - `object_clean`
  - `action_noisy`
  - `action_clean`
- enforces causal object access through metadata-driven mask construction
- keeps object as condition only
  - no object noisy branch
  - no object diffusion target
  - no object output head
- accounts for object tokens in KV-cache sizing and inference preparation

### Training and inference path

Primary implementation files:

- `wan_va/train.py`
- `wan_va/wan_va_server.py`
- `wan_va/configs/va_droid_cfg.py`
- `wan_va/configs/va_droid_train_cfg.py`

Implemented behavior:

- DROID-specific config registration and CLI overrides
- object stream preparation inside training input dict
- nested object tensors moved to device correctly
- server-side object observation parsing
- object-aware KV-cache writes during observed history updates
- no fabricated future object tokens during rollout

## Debugging Timeline

I debugged the new path in the order below, always re-running verification after each fix.

### 1. Pretrained root was unresolved

Symptom:

- training stopped before startup because the config still pointed at a placeholder pretrained path

Root cause:

- the train entrypoint did not robustly validate or resolve a usable pretrained root

Fix:

- added `resolve_pretrained_root(...)` in `wan_va/train.py`
- validation now requires `transformer/config.json`
- CLI root takes precedence and failures are explicit

Result:

- the user-supplied pretrained root was accepted and training moved past startup

### 2. Module import crashed on heavyweight optional dependencies

Symptom:

- training/import startup hit failures from eager imports of model/vae-related utilities

Root cause:

- package import boundaries were too eager for smoke validation paths

Fix:

- made imports lazy in:
  - `wan_va/__init__.py`
  - `wan_va/dataset/__init__.py`
  - `wan_va/modules/__init__.py`
  - `wan_va/modules/utils.py`
  - `wan_va/wan_va_server.py`

Result:

- training CLI and tests could import the necessary modules without tripping unrelated heavy dependencies

### 3. Modified transformer left new object embedding on meta device

Symptom:

- loading the pretrained transformer with a new `object_patch_embedding_mlp` caused a meta-tensor failure

Root cause:

- the new object embedding parameters were not materialized after `from_pretrained(...)`

Fix:

- updated `wan_va/modules/utils.py` so `load_transformer(...)` materializes `object_patch_embedding_mlp` when it remains on meta

Result:

- model loading completed cleanly with the new object parameters

### 4. Single-process training still tried to behave like distributed

Symptom:

- smoke training on one GPU hit distributed assumptions

Root cause:

- `init_distributed(...)` unconditionally followed the multi-process path

Fix:

- updated `wan_va/distributed/util.py` to no-op when `world_size <= 1`

Result:

- single-GPU smoke could use the same training entrypoint safely

### 5. Dataset initialization stalled around multiprocessing pool behavior

Symptom:

- dataset setup became brittle when smoke runs used effectively single-worker initialization

Root cause:

- `construct_lerobot_multi_processor(...)` still created a multiprocessing pool even for one worker

Fix:

- added `resolve_dataset_init_worker(...)` in `wan_va/train.py`
- changed `wan_va/dataset/lerobot_latent_dataset.py` to skip `Pool(...)` entirely when `num_init_worker <= 1`

Result:

- dataset construction became stable for smoke runs

### 6. Nested object tensors were not moved onto device

Symptom:

- training failed once object tensors reached the nested input path

Root cause:

- device transfer logic only handled shallow tensor structures

Fix:

- added recursive `_move_to_device(...)` in `wan_va/train.py`
- updated `convert_input_format(...)` to support nested dict/list/tuple structures

Result:

- object stream tensors moved correctly with the rest of the batch

### 7. Plain modules did not expose `set_requires_gradient_sync`

Symptom:

- gradient sync setup failed on non-FSDP/plain module cases

Root cause:

- training step assumed the transformer always had `set_requires_gradient_sync(...)`

Fix:

- added `_set_gradient_sync(...)` helper in `wan_va/train.py`
- the call is now guarded with `hasattr(...)`

Result:

- training step became robust across smoke and wrapped-model cases

### 8. Real smoke object latent shape did not match compact high-cam layout

Symptom:

- smoke dataset object latent metadata did not match the intended `16 x 20` latent grid

Root cause:

- initial temporary latent artifact used an unrealistic `1 x 1` spatial setup

Fix:

- rebuilt the smoke object latent metadata to:
  - `latent_num_frames=13`
  - `latent_height=16`
  - `latent_width=20`
  - flattened latent shape `[4160, 48]`

Result:

- smoke data matched the compact high-cam object stream expectations

### 9. Action loss weight reshape used video timestep shape

Symptom:

- one-GPU smoke run entered training and then failed inside `compute_loss(...)` with:
  - `RuntimeError: shape '[1, 13]' is invalid for input of size 4`

Root cause:

- action loss weighting reused latent timestep shape `(Bn, Fn)` instead of action timestep shape

Fix:

- updated `wan_va/train.py`:
  - latent weights still reshape with latent `(Bn, Fn)`
  - action weights now reshape with action `(Ba, Fa)`

Relevant lines:

- `wan_va/train.py:280`
- `wan_va/train.py:282`

Result:

- 1-step training completed successfully on both 1 GPU and 8 GPUs

### 10. Distributed cleanup emitted NCCL warning noise

Symptom:

- multi-GPU smoke succeeded but printed two warnings:
  - `barrier(): using the device under current context...`
  - `destroy_process_group() was not called before program exit`

Root cause:

- `init_process_group(...)` was called without `device_id`
- training exit path did not destroy the process group

Fix:

- updated `wan_va/distributed/util.py:24` to pass `device_id=local_rank`
- updated `wan_va/train.py:649` so `run(...)` always calls `dist.destroy_process_group()` in `finally`

Result:

- the follow-up 8-GPU smoke finished without those two warnings

## Validation Commands and Results

### Unit and integration tests

Command:

```bash
/scratch/project/prj-02-phai-lab/lulin/post/bin/python -m pytest \
  tests/test_droid_object_conversion.py \
  tests/test_lerobot_object_dataset.py \
  tests/test_object_condition_model.py \
  tests/test_object_condition_server.py \
  tests/test_train_cli.py \
  tests/test_attach_object_condition_to_latents.py -v
```

Latest result:

- `29 passed in 7.78s`

### 1-GPU training smoke

Command:

```bash
TMP_BASE=/scratch/project/prj-02-phai-lab/lulin/tmp_droid_object_smoke_2349178
DATASET_ROOT="$TMP_BASE/dataset"
PRETRAINED_ROOT=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/lingbotVA_base_ckpt
WANVA_DISABLE_COMPILE=1 srun --immediate=60 -p short --gres=gpu:H200:1 --time=00:10:00 \
  /scratch/project/prj-02-phai-lab/lulin/post/bin/python -m wan_va.train \
  --config-name droid_train \
  --pretrained-root "$PRETRAINED_ROOT" \
  --dataset-path "$DATASET_ROOT" \
  --empty-emb-path "$DATASET_ROOT/empty_emb.pt" \
  --enable-wandb false \
  --num-steps 1 \
  --batch-size 1 \
  --gradient-accumulation-steps 1 \
  --load-worker 0 \
  --dataset-init-worker 1
```

Observed result:

- training entered the loop and completed `1/1` steps successfully

### First 8-GPU distributed smoke

Command:

```bash
TMP_BASE=/scratch/project/prj-02-phai-lab/lulin/tmp_droid_object_smoke_2349178
DATASET_ROOT="$TMP_BASE/dataset"
PRETRAINED_ROOT=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/lingbotVA_base_ckpt
WANVA_DISABLE_COMPILE=1 srun --immediate=60 -p short --nodes=1 --ntasks=1 --gres=gpu:H200:8 --time=00:15:00 \
  /scratch/project/prj-02-phai-lab/lulin/post/bin/python -m torch.distributed.run \
  --nproc_per_node=8 --master_port 29611 \
  -m wan_va.train \
  --config-name droid_train \
  --pretrained-root "$PRETRAINED_ROOT" \
  --dataset-path "$DATASET_ROOT" \
  --empty-emb-path "$DATASET_ROOT/empty_emb.pt" \
  --enable-wandb false \
  --num-steps 1 \
  --batch-size 1 \
  --gradient-accumulation-steps 1 \
  --load-worker 0 \
  --dataset-init-worker 1
```

Slurm job:

- `60506`

Observed result:

- training completed `1/1` steps successfully
- this run still showed the two distributed cleanup warnings that were later fixed

### Final 8-GPU distributed smoke after warning cleanup

Command:

```bash
TMP_BASE=/scratch/project/prj-02-phai-lab/lulin/tmp_droid_object_smoke_2349178
DATASET_ROOT="$TMP_BASE/dataset"
PRETRAINED_ROOT=/scratch/project/prj-02-phai-lab/lulin/fewshotWM/lingbotVA_base_ckpt
WANVA_DISABLE_COMPILE=1 srun --immediate=60 -p short --nodes=1 --ntasks=1 --gres=gpu:H200:8 --time=00:15:00 \
  /scratch/project/prj-02-phai-lab/lulin/post/bin/python -m torch.distributed.run \
  --nproc_per_node=8 --master_port 29621 \
  -m wan_va.train \
  --config-name droid_train \
  --pretrained-root "$PRETRAINED_ROOT" \
  --dataset-path "$DATASET_ROOT" \
  --empty-emb-path "$DATASET_ROOT/empty_emb.pt" \
  --enable-wandb false \
  --num-steps 1 \
  --batch-size 1 \
  --gradient-accumulation-steps 1 \
  --load-worker 0 \
  --dataset-init-worker 1
```

Slurm job:

- `60507`

Observed result:

- training completed `1/1` steps successfully
- the previous `barrier` device warning disappeared
- the previous `destroy_process_group()` warning disappeared
- the remaining `flex_attention called without torch.compile()` message is expected because this smoke explicitly sets `WANVA_DISABLE_COMPILE=1`

## Current Status

The requested implementation is now in a working, validated state for smoke-scale post-training:

- DROID mask-backed episode conversion is implemented
- object condition is wired through dataset, model, training, and inference
- object condition is causal and integrated as `object_clean`
- object metadata is attached directly to object latents
- no fallback path was added for object condition
- one-GPU smoke training succeeds
- eight-GPU distributed smoke training succeeds
- relevant pytest coverage passes

## Additional 16-Node Validation

After the implementation was stable on 1 GPU, 8 GPUs, and 2 nodes x 8 GPUs, I also validated true multi-node startup and short optimization behavior on:

- `16 nodes x 8 GPUs = 128 GPUs`

### 2-node launcher validation

Before using 16 nodes, I validated the multi-node launcher on:

- `2 nodes x 8 GPUs = world size 16`

The first attempt failed because the shell quoting in the Slurm launcher swallowed the CLI overrides, so each rank fell back to the repo-local default `ckpt/` path and raised:

- `FileNotFoundError: Unable to resolve a valid pretrained model root ... Checked: repo_default=.../ckpt missing[transformer/config.json]`

This was not a model or distributed bug. It was a launcher quoting bug.

After fixing the command so `PRETRAINED_ROOT` and `DATASET_ROOT` were exported into each task environment, the 2-node run succeeded.

Successful job:

- `60523`

Observed result:

- `world size: 16`
- training completed `1/1` step successfully

### 16-node short loss experiment: 6 steps

Successful job:

- `60525`

Cluster accounting:

- `COMPLETED`
- partition: `medium`
- allocated nodes: `16`
- elapsed: `00:03:57`

Observed rank-0 progress values:

- step 0: `latent_loss=0.0724`, `action_loss=17996869632`
- step 1: `latent_loss=0.0774`, `action_loss=18143217664`
- step 2: `latent_loss=0.0767`, `action_loss=18770411520`
- step 3: `latent_loss=0.0770`, `action_loss=19649470464`
- step 4: `latent_loss=0.0753`, `action_loss=18914045952`
- step 5: `latent_loss=0.0797`, `action_loss=18808535040`

Conclusion:

- the 16-node path itself was fully functional
- loss did **not** show a clean downward trend within only 6 steps
- this was not enough evidence to say “loss is descending normally”

### 16-node longer loss experiment: 20 steps

Successful job:

- `60526`

Cluster accounting:

- `COMPLETED`
- partition: `medium`
- allocated nodes: `16`
- elapsed: `00:03:40`

Observed rank-0 progress values:

- step 0: `latent_loss=0.0801`, `action_loss=18476449792`
- step 5: `latent_loss=0.0775`, `action_loss=18658807808`
- step 10: `latent_loss=0.0795`, `action_loss=18551617536`
- step 15: `latent_loss=0.0722`, `action_loss=18565298176`
- step 18: `latent_loss=0.0763`, `action_loss=17687074816`
- step 19: `latent_loss=0.0740`, `action_loss=17969854464`

Conclusion:

- after extending the window to 20 steps, the loss showed a **mild overall downward trend**, but not a monotonic one
- latent loss improved from `0.0801` to `0.0740`
- action loss improved from `18.476B` to `17.970B`, with the best observed value `17.687B` at step 18
- this is consistent with “optimization is working” on the repeated tiny smoke dataset
- this is **not** strong evidence of stable large-scale training quality on a real latent dataset, because the experiment still used the single-episode smoke dataset repeatedly across 128 GPUs

### Interpretation

The correct conclusion from the 16-node experiments is:

- distributed training at `128 GPUs` is launching and running correctly
- gradients are updating the model and the loss can move downward over a longer window
- the result is only a **smoke-level optimization check**
- a meaningful judgment about real loss curves still requires a larger real DROID latent dataset rather than the single-episode smoke dataset

## 16-Node Real DROID Data Production And Early Finetune

After the smoke-only validation above, I switched to the real DROID-TACC data conversion and latent pipeline, still under the user's constraint that:

- object masks come from `lulin/fewshotWM/propose/outputs/.../masks/.../object/frame_*.png`
- only mask-backed episodes are kept
- latent extraction should also use `16 nodes`

### Real dataset sharding result

I first converted the intended “1k” DROID subset into 16 independent LeRobot-format shards under:

- `/scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v1`

Final verified shard-level counts:

- shard count: `16`
- valid converted episodes: `676`
- total latent files after extraction: `2028`
- total object latent files: `676`
- total `empty_emb.pt` files: `16`

Important note:

- although the requested target was “1k data”, the strict mask-backed conversion path produced `676` complete usable episodes
- I did **not** pad, synthesize, or fall back to missing-object episodes
- the final training run therefore used the full valid real set that actually satisfied the no-fallback object-condition requirement

### 16-node latent extraction

Successful job:

- `60655`

Cluster accounting:

- `COMPLETED`
- elapsed: `00:04:06`

Launcher shape:

- `16 nodes`
- `8 tasks per node`
- each node handled one dataset shard
- each local GPU rank handled one `extract_lerobot_latents` shard partition

Verified outcome:

- latent extraction completed across all `16` dataset shards
- the parent dataset contained `2028` `.pth` files after extraction
- per-shard counts matched the expected `3` latent artifacts per episode
  - `cam_high`
  - `cam_wrist`
  - `object_rgb_high`

### 16-node object metadata attach

Successful job:

- `60657`

Cluster accounting:

- `COMPLETED`
- elapsed: `00:00:16`

Verified outcome:

- all `676` object latent files were updated
- a real object latent payload now contains:
  - `visibility`
  - `confidence`
  - `frame_ids`
  - `source_frame_ids`

This confirmed that the object condition was not only extracted, but also attached into the latent artifacts that training actually consumes.

### 16-node real-data startup smoke

Successful job:

- `60658`

Cluster accounting:

- `COMPLETED`
- elapsed: `00:03:29`

Dataset used:

- parent dataset path:
  - `/scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v1`
- empty embedding:
  - `/scratch/project/prj-02-phai-lab/lulin/droid_object_1k_lerobot_shards_v1/shard-000/empty_emb.pt`

Observed rank-0 step-0 value:

- `latent_loss=0.3133`
- `action_loss=54343049216`

Conclusion:

- real parent-dataset discovery across 16 shards worked
- distributed training on the real latent dataset launched successfully at `128 GPUs`
- object-conditioned training on the real converted dataset reached and completed the first optimizer step

### 16-node real-data early finetune: 10 steps

Successful job:

- `60661`

Cluster accounting:

- `COMPLETED`
- elapsed: `00:03:05`

Saved logs:

- `/scratch/project/prj-02-phai-lab/lulin/fewshotWM/.worktrees/droid-object-condition/train_out/droid_object_676_real_16n_10step/train_node0.log`

Observed rank-0 progress values:

- step 0: `latent_loss=0.3315`, `action_loss=53759373312`
- step 1: `latent_loss=0.3358`, `action_loss=51777216512`
- step 2: `latent_loss=0.3260`, `action_loss=46377254912`
- step 3: `latent_loss=0.3391`, `action_loss=58336526336`
- step 4: `latent_loss=0.3334`, `action_loss=67347906560`
- step 5: `latent_loss=0.3234`, `action_loss=62076125184`
- step 6: `latent_loss=0.3293`, `action_loss=66339373056`
- step 7: `latent_loss=0.3199`, `action_loss=46425767936`
- step 8: `latent_loss=0.3342`, `action_loss=73764864000`
- step 9: `latent_loss=0.3318`, `action_loss=61807812608`

Interpretation:

- the real-data run is stable enough to complete at `16 nodes x 8 GPUs`
- the losses are clearly **not monotonic**
- the best latent loss in this 10-step window was:
  - step 7: `0.3199`
- the best action loss in this 10-step window was:
  - step 2: `46377254912`
- compared with step 0, the final step 9:
  - latent loss was effectively flat to slightly worse: `0.3315 -> 0.3318`
  - action loss was worse: `53.76B -> 61.81B`

Correct conclusion:

- optimization is running on the real mask-backed DROID latent dataset
- training is not diverging immediately
- within only `10` warmup-dominated steps, the curve is noisy and does **not** yet justify claiming a clean downward trend
- to evaluate meaningful convergence, a longer real-data run is still required

### Current practical status

At this point, the full requested path has been exercised on real data with 16-node scale:

- DROID mask-backed conversion: completed
- real latent extraction on `16 nodes`: completed
- object metadata attachment on `16 nodes`: completed
- real-data object-conditioned finetune launch on `16 nodes`: completed
- early real-data loss capture: completed

## Remaining Notes

1. The earlier smoke dataset is still useful for fast regression checks, but the most recent validation in this report now also includes the real converted DROID latent dataset.
2. The real-data “1k” path currently yields `676` valid usable episodes under the strict no-fallback mask-backed filtering rule.
3. The real-data 10-step run proves launch and optimization activity, but it is too short and too warmup-heavy to support a strong convergence claim.
4. The multi-node runs here were done with `WANVA_DISABLE_COMPILE=1` to keep debugging deterministic. Re-enabling compile for performance remains a separate tuning step rather than a correctness blocker.
