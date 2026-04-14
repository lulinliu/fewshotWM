# LingBot-VA: Design Document

> Causal World Modeling + Action Inference via AR-Diffusion

---

## 1. Overview

LingBot-VA is an Autoregressive Diffusion (AR-Diffusion) framework that **simultaneously** performs world modeling (predicting future video frames) and action inference (predicting robot actions) within a single unified transformer. The core idea is: first imagine what the world will look like, then decide what action to take — both generated from the same model in a causally structured sequence.

### 1.1 Core Architecture

```
┌─────────────────────────────────────────────────────┐
│            WanTransformer3D (30 layers)              │
│                                                     │
│  Input: Interleaved [Video Latent | Action] tokens  │
│  Attention: Causal (video before action per chunk)   │
│  Output: Denoised video latents + action predictions │
└─────────────────────────────────────────────────────┘
```

| Component | Spec |
|-----------|------|
| Backbone | Wan2.2 Transformer (30 layers, 24 heads, dim=3072) |
| Diffusion | Flow Matching (linear interpolation schedule) |
| Video VAE | Wan2.2 VAE (48 latent channels, 16x spatial compression) |
| Text Encoder | T5 (4096-dim embeddings) |
| Action Dim | 30 (2 arms x [EEF(7) + Joints(7) + Gripper(1)]) |
| Attention | FlexAttention with causal block masking |

---

## 2. Data Representation

### 2.1 Video Latent

Raw camera images are encoded offline by the Wan2.2 VAE into latent representations.

```
Raw Image:     [B, 3, F, H=256, W=256]        (per camera)
                        │
                   Wan2.2 VAE Encoder
                        │
                        ▼
VAE Latent:    [B, 48, F, H=16, W=16]          (per camera)
                        │
               Concat cameras on W axis
                        │
                        ▼
Final Latent:  [B, 48, F, H=16, W=32]          (2 cameras)
                        │
               Per-channel normalization
               (μ - mean) / std
                        │
                        ▼
Normalized:    [B, 48, F, 16, 32]
```

### 2.2 Action

Actions are represented as a 30-dimensional vector per timestep, covering dual-arm control:

```
Action vector (30 dims):
├── Left arm EEF position + quaternion   (7)
├── Left arm joint angles                (7)
├── Left gripper                         (1)
├── Right arm EEF position + quaternion  (7)
├── Right arm joint angles               (7)
└── Right gripper                        (1)

Normalization: Quantile-based
  normalized = (raw - q01) / (q99 - q01) * 2 - 1   →  [-1, 1]
  
Reshaped for model:  [B, 30, F, 8, 1]
  where 8 = action_per_frame (temporal sub-steps per video frame)
```

### 2.3 Text Prompt

Task description encoded by T5:

```
"Pick up the red cube and place it on the table"
                        │
                   T5 Text Encoder
                        │
                        ▼
Text Embedding:  [B, L, 4096]   (L = sequence length, max 512)
```

### 2.4 Grid ID (Positional Encoding)

Every token carries a 4D position ID for RoPE:

```
grid_id = [frame_id, height_id, width_id, type]
  type = 0  →  video latent token
  type = 1  →  action token
```

---

## 3. Training Pipeline

### 3.1 Overview

Training uses **pre-extracted** VAE latents and T5 embeddings (no encoder forward pass during training). The model learns to predict the velocity field `v = noise - sample` via Flow Matching, for both video and action simultaneously in one forward pass.

### 3.2 Data Pipeline

```
Pre-extracted Dataset (LeRobot format)
│
├── latents/*.pth          ← VAE-encoded video latents (offline)
├── text_emb (in .pth)     ← T5 text embeddings (offline)
├── action (from hf_dataset)← raw action sequences
└── empty_emb.pt           ← empty text embedding for CFG dropout
```

**Dataset `__getitem__` returns:**

| Field | Shape | Description |
|-------|-------|-------------|
| `latents` | `[48, F, H, W]` | Normalized VAE latent (multi-cam concatenated on W) |
| `text_emb` | `[L, 4096]` | T5 embedding (10% prob replaced with empty for CFG) |
| `actions` | `[30, F, N, 1]` | Quantile-normalized action sequence |
| `actions_mask` | `[30, F, N, 1]` | Bool mask for valid action channels |

### 3.3 Noise Addition (Flow Matching)

Each frame gets an **independently sampled** timestep (not all frames share the same t):

```
For each frame f in [0, F):
    t_f ~ Uniform(0, 1)    →   mapped to scheduler timestep
    
noisy_latent[:, :, f] = (1 - σ_f) * clean[:, :, f]  +  σ_f * noise[:, :, f]
target[:, :, f]       = noise[:, :, f] - clean[:, :, f]     (velocity)
```

**Two separate schedulers** with different noise schedules:

| | Video | Action |
|-|-------|--------|
| SNR shift | 5.0 | 1.0 |
| Noisy conditioning prob | 0.5 | 0.0 |

**Noisy conditioning** (video only, 50% prob): the "clean" condition tokens are also lightly noised with a random timestep sampled from [0.5, 1.0], forcing the model to denoise even from imperfect conditions.

### 3.4 Input Construction

The forward pass processes **4 token groups** concatenated into one sequence:

```
Sequence = [ noisy_video | cond_video | noisy_action | cond_action ]
             ↑              ↑             ↑               ↑
          to denoise     context       to denoise       context
          (noise_id=0)  (noise_id=1)  (noise_id=0)    (noise_id=1)
```

Additional randomization per sample:
- `chunk_size` ~ randint(1, 5): how many frames form one causal chunk
- `window_size` ~ randint(4, 65): attention lookback window in chunks

### 3.5 Attention Mask (FlexAttention)

The causal structure is enforced via a compiled FlexAttention block mask:

**Frame ID assignment** (interleaved video-action ordering):
```
video chunks  → even frame_id:  0, 2, 4, 6, ...
action chunks → odd  frame_id:  1, 3, 5, 7, ...

Timeline:  [V_chunk0, A_chunk0, V_chunk1, A_chunk1, ...]
frame_id:  [   0    ,    1    ,    2    ,    3    , ...]
```

**Attention rules:**

| Query (Q) → Key (K) | Rule | Intuition |
|----------------------|------|-----------|
| clean → clean | **Causal** (frame_kv ≤ frame_q) | Context tokens see all past context |
| noisy → clean | **Strict causal** (frame_kv < frame_q) | Noisy tokens see past context, NOT their own clean version |
| noisy → noisy | **Self-chunk only** (frame_kv = frame_q) | Noisy tokens only interact within the same chunk |
| All | **Window** (\|frame_q - frame_kv\| ≤ window_size) | Bounded lookback |
| All | **Same batch** (seq_id_q = seq_id_kv) | No cross-batch attention |

**Why this matters:**
- Action tokens (odd frame_id) can attend to the same timestep's video tokens (even frame_id, which is smaller), so **action generation is conditioned on video prediction**.
- Video tokens CANNOT see same-timestep action tokens (would be future), preserving causal ordering.
- This lets the model learn: "first predict what the world looks like → then decide what to do".

```
          can attend to
          ─────────────►

 V0  A0  V1  A1  V2  A2
 ──  ──  ──  ──  ──  ──
 V0: [V0]
 A0: [V0, A0]
 V1: [V0, A0, V1]
 A1: [V0, A0, V1, A1]
 V2: [V0, A0, V1, A1, V2]
 A2: [V0, A0, V1, A1, V2, A2]
 
 (shown for clean→clean / noisy→clean rules; 
  noisy→noisy is self-chunk only)
```

### 3.6 Model Forward (Training)

```python
# 1. Embed all 4 token groups
latent_hidden     = patch_embedding_mlp(noisy_video_latent)     # [B, seq, 3072]
cond_latent_hidden = patch_embedding_mlp(cond_video_latent)
action_hidden     = action_embedder(noisy_action)
cond_action_hidden = action_embedder(cond_action)

# 2. Concatenate into single sequence
hidden = cat([latent, cond_latent, action, cond_action], dim=seq)

# 3. Build RoPE from grid_ids, time embeddings from timesteps
rotary_emb = rope(grid_ids)
temb = time_embed(timesteps)        # separate embedders for video vs action

# 4. Pad to multiple of 128 (FlexAttention requirement)

# 5. Apply FlexAttention causal mask

# 6. 30 transformer blocks
for block in blocks:
    hidden = block(hidden, text_emb, timestep_proj, rotary_emb)

# 7. Split and project
video_pred  = proj_out(hidden[:latent_len])         # → [B, seq, 48*patch]
action_pred = action_proj_out(hidden[action_slice])  # → [B, seq, 30]
```

### 3.7 Loss

```
Video Loss:
  L_video = mean( MSE(video_pred, velocity_target) × flow_match_weight_per_frame )

Action Loss:
  L_action = mean( MSE(action_pred, velocity_target) × flow_match_weight_per_frame × action_mask )

Total Loss:
  L = L_video + L_action
```

Both losses use per-frame Flow Match training weights derived from the scheduler.

### 3.8 Optimization

| Parameter | Value |
|-----------|-------|
| Optimizer | AdamW (fused) |
| Learning rate | 1e-5 (robotwin) / 1e-4 (demo) |
| Betas | (0.9, 0.95) |
| Weight decay | 0.1 |
| LR schedule | Warmup (10 steps) → Constant |
| Grad clipping | max_norm = 2.0 |
| Grad accumulation | 1-8 steps |
| Precision | bfloat16 (FSDP mixed precision) |
| Activation checkpointing | Enabled |
| Total steps | 2,000 (demo) / 50,000 (robotwin) |
| Save interval | 50-1,000 steps |

### 3.9 Training Pipeline Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                     TRAINING PIPELINE                           │
│                                                                 │
│  ┌──────────────┐   ┌──────────────┐   ┌──────────────────┐    │
│  │ Pre-extracted │   │ Pre-extracted │   │ Action Sequence  │    │
│  │ VAE Latent   │   │ T5 Text Emb  │   │ (LeRobot format) │    │
│  │ [48,F,H,W]   │   │ [L,4096]     │   │ [30,F,N,1]       │    │
│  └──────┬───────┘   └──────┬───────┘   └────────┬─────────┘    │
│         │                  │                     │              │
│         ▼                  │                     ▼              │
│  ┌──────────────┐          │            ┌──────────────────┐    │
│  │ Flow Match   │          │            │ Flow Match       │    │
│  │ Add Noise    │          │            │ Add Noise        │    │
│  │ (shift=5.0)  │          │            │ (shift=1.0)      │    │
│  │ per-frame t  │          │            │ per-frame t      │    │
│  │              │          │            │                  │    │
│  │ 50% noisy    │          │            │ no noisy cond    │    │
│  │ conditioning │          │            │                  │    │
│  └──┬───────┬───┘          │            └──┬───────┬───────┘    │
│     │       │              │               │       │            │
│  noisy   condition         │            noisy   condition       │
│  video    video            │            action   action         │
│     │       │              │               │       │            │
│     └───┬───┘              │               └───┬───┘            │
│         │                  │                   │                │
│         ▼                  ▼                   ▼                │
│  ┌──────────────────────────────────────────────────────┐       │
│  │    Concatenate: [noisy_V | cond_V | noisy_A | cond_A]│       │
│  │    + Grid IDs (RoPE)                                 │       │
│  │    + Timestep Embeddings (separate for V and A)      │       │
│  │    + Text Embedding (cross-attention)                │       │
│  └──────────────────────┬───────────────────────────────┘       │
│                         │                                       │
│                         ▼                                       │
│  ┌──────────────────────────────────────────────────────┐       │
│  │          WanTransformer3D (30 layers)                │       │
│  │                                                      │       │
│  │  FlexAttention Causal Mask:                          │       │
│  │  ┌─────────────────────────────────────────┐         │       │
│  │  │ clean→clean : causal (see past)         │         │       │
│  │  │ noisy→clean : strict causal (past only) │         │       │
│  │  │ noisy→noisy : self-chunk only           │         │       │
│  │  │ + window_size limit                     │         │       │
│  │  └─────────────────────────────────────────┘         │       │
│  │                                                      │       │
│  │  Self-Attn → Cross-Attn(text) → FFN                  │       │
│  │  + RoPE 3D positional encoding                       │       │
│  └─────────────┬────────────────────┬───────────────────┘       │
│                │                    │                            │
│                ▼                    ▼                            │
│        ┌──────────────┐    ┌──────────────────┐                 │
│        │ proj_out      │    │ action_proj_out  │                 │
│        │ video_pred    │    │ action_pred      │                 │
│        └──────┬───────┘    └────────┬─────────┘                 │
│               │                     │                            │
│               ▼                     ▼                            │
│  ┌───────────────────────────────────────────────────┐          │
│  │ L = MSE(video_pred, target) × weight              │          │
│  │   + MSE(action_pred, target) × weight × mask      │          │
│  └───────────────────────┬───────────────────────────┘          │
│                          │                                      │
│                          ▼                                      │
│               AdamW + Grad Clip (2.0)                           │
│               + FSDP + Activation Checkpointing                 │
└─────────────────────────────────────────────────────────────────┘
```

---

## 4. Inference Pipeline

### 4.1 Two Inference Modes

| Mode | Input | Use Case |
|------|-------|----------|
| **i2va** (Image-to-Video-Action) | Single first-frame image per camera + text prompt | Offline: generate full trajectory from one image |
| **server** (Online Streaming) | Continuous observation stream + text prompt | Online: predict next actions from live camera feed |

### 4.2 Mode 1: i2va (Image-to-Video-Action)

**Input:**
- One RGB image per camera (e.g., `top.png`, `wrist.png`) at 256x256
- Text prompt describing the task

**Pipeline:**

```
Step 1: Reset
  - Clear all KV caches
  - Encode text prompt via T5 → prompt_embeds [B, L, 4096]

Step 2: Encode first frame
  - VAE encode the single observation → init_latent [1, 48, 1, 16, 32]
  - This becomes the conditioning for frame 0

Step 3: Autoregressive chunk generation (loop N chunks)
  │
  │  For chunk_id = 0, 1, 2, ..., N-1:
  │
  │  ┌─────────────────────────────────────────────────┐
  │  │ Video Denoising (5 steps)                       │
  │  │                                                 │
  │  │ noise = randn([1, 48, 4, H, W])                │
  │  │                                                 │
  │  │ if chunk_id == 0:                               │
  │  │   latent_cond = init_latent[:,:,0:1]  ← real!  │
  │  │ else:                                           │
  │  │   latent_cond = None  ← fully generated         │
  │  │                                                 │
  │  │ for t in [T_max → 0]:  (5 iterations)           │
  │  │   pred = transformer(noisy, t, text, grid_id)   │
  │  │   pred = CFG(pred, scale=5.0)                   │
  │  │   latent = scheduler.step(pred, t, latent)      │
  │  │   latent[:,:,0:1] = cond  (if chunk 0)          │
  │  │                                                 │
  │  │ On last step: update KV cache                   │
  │  └───────────────────────┬─────────────────────────┘
  │                          │
  │  ┌───────────────────────┴─────────────────────────┐
  │  │ Action Denoising (10 steps)                     │
  │  │                                                 │
  │  │ noise = randn([1, 30, 4, 8, 1])                │
  │  │                                                 │
  │  │ for t in [T_max → 0]:  (10 iterations)          │
  │  │   pred = transformer(noisy, t, text, grid_id)   │
  │  │          (uses cached video KV!)                │
  │  │   pred = CFG(pred, scale=1.0)                   │
  │  │   action = scheduler.step(pred, t, action)      │
  │  │   action[:, ~mask] = 0                          │
  │  │                                                 │
  │  │ On last step: update KV cache                   │
  │  └───────────────────────┬─────────────────────────┘
  │                          │
  │  Actions = inverse_quantile_norm(action)
  │  Actions = action[used_channel_ids]
  │
  └─── next chunk (KV cache carries forward) ──►

Step 4: (Optional) VAE decode all latents → predicted video
```

**Key behavior:**
- Only **frame 0 of chunk 0** is the real image; everything else is generated from noise
- Each chunk generates 4 frames of video + 4×8 action steps
- KV cache accumulates across chunks, enabling long-horizon generation
- Video is denoised first, then action uses the cached video KV

**Output:**
- `action`: `[C_used, F=4]` per chunk — sent to robot
- `latents`: `[1, 48, 4, H, W]` per chunk — optionally decoded to video

### 4.3 Mode 2: Server (Online Streaming)

**Input per cycle:**
- Current RGB observation from cameras
- Current robot state (proprioception)
- Text prompt (set once at reset)

**Pipeline:**

```
┌─── Reset ───────────────────────────────────────────┐
│  Clear KV cache, encode prompt, init parameters     │
└──────────────────────────┬──────────────────────────┘
                           │
                           ▼
┌─── Compute KV Cache ────────────────────────────────┐
│                                                     │
│  obs_latent = VAE.encode(current_camera_images)     │
│  action_state = quantile_normalize(robot_state)     │
│                                                     │
│  if first step:                                     │
│    obs_latent = cat([init_latent, obs_latent])      │
│                                                     │
│  transformer(obs_latent, update_cache=2)  ← cache   │
│  transformer(action_state, update_cache=2) ← cache  │
│                                                     │
│  frame_st_id += num_frames                          │
└──────────────────────────┬──────────────────────────┘
                           │
                           ▼
┌─── Infer ───────────────────────────────────────────┐
│                                                     │
│  Video Denoising (5 steps, from random noise)       │
│    conditioned on all cached history via KV cache    │
│                                                     │
│  Action Denoising (10 steps, from random noise)     │
│    conditioned on cached history + just-denoised video│
│                                                     │
│  Return: action sequence for this chunk             │
└──────────────────────────┬──────────────────────────┘
                           │
                           ▼
              Send action to robot controller
                           │
                           ▼
              Receive new observation
                           │
                  ┌────────┘
                  ▼
          ┌─── Compute KV Cache ──► Infer ──► ...  (loop)
```

**Key difference from i2va:**
- **Real observations keep coming in** at every cycle (not just frame 0)
- `compute_kv_cache` encodes real observations and stores them
- `infer` predicts the NEXT chunk of actions based on accumulated cache
- The model continuously grounds its predictions in real-world observations

### 4.4 Inference Parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| `frame_chunk_size` | 4 | Video frames generated per inference call |
| `action_per_frame` | 8 | Action sub-steps per video frame |
| `attn_window` | 30 | KV cache lookback window (in chunks) |
| `num_inference_steps` | 5 | Video denoising iterations |
| `action_num_inference_steps` | 10 | Action denoising iterations |
| `guidance_scale` (video) | 5.0 | Classifier-free guidance strength |
| `guidance_scale` (action) | 1.0 | Typically no guidance for actions |
| `snr_shift` (video) | 5.0 | Noise schedule shift |
| `snr_shift` (action) | 1.0 | Noise schedule shift |

### 4.5 Inference Output

**Per chunk:**

| Output | Shape | Description |
|--------|-------|-------------|
| Action sequence | `[C_used, F=4]` | Physical-unit actions after inverse normalization |
| Video latent | `[1, 48, 4, H, W]` | (Optional) for visualization |

**Action dimensions (after channel selection):**

Depends on config. Example for demo:
```
used_action_channel_ids = [0, 1, 2, 3, 4, 28]
→ 6 effective action dims out of 30
```

For RoboTwin (dual-arm):
```
Full 30 dims: Left EEF(7) + Left Joints(7) + Left Gripper(1)
            + Right EEF(7) + Right Joints(7) + Right Gripper(1)
```

---

## 5. Key Design Decisions

### 5.1 Why interleaved video-action in one sequence?

The causal ordering `[V_t, A_t, V_{t+1}, A_{t+1}, ...]` means:
- **A_t can attend to V_t** (action sees current world state prediction)
- **V_{t+1} can attend to A_t** (next frame prediction is informed by the action taken)
- This creates a natural "world model → policy" loop within a single transformer

### 5.2 Why per-frame independent timesteps during training?

Instead of denoising all frames with the same timestep, each frame gets its own random t. This means:
- The model learns to denoise frames at different noise levels simultaneously
- Clean context frames and noisy prediction frames coexist naturally
- This matches the inference setting where cached clean frames condition noisy generation

### 5.3 Why noisy conditioning (50% for video)?

During training, the "clean" condition video tokens have a 50% chance of being lightly noised (t ~ [0.5, 1.0]). This:
- Prevents the model from relying on perfectly clean context
- Improves robustness during autoregressive inference where prediction errors accumulate
- Acts as a form of data augmentation

### 5.4 Why random chunk_size and window_size during training?

- `chunk_size ~ randint(1,5)`: teaches the model to handle variable-length chunks
- `window_size ~ randint(4,65)`: teaches the model to work with different context lengths
- At inference, these are fixed (chunk_size=4, window=30), but training randomization improves generalization

### 5.5 Why separate noise schedules (snr_shift)?

- Video (shift=5.0): heavier noise schedule, more denoising needed for pixel-level detail
- Action (shift=1.0): lighter schedule, actions are lower-dimensional and easier to denoise
- This matches the different difficulty levels: generating coherent video is harder than predicting action vectors

### 5.6 Why pre-extract latents for training?

- VAE has ~0.4B params — keeping it in GPU during training wastes VRAM
- T5 is even larger — same reasoning
- Latent extraction is a one-time cost; training runs for thousands of steps
- This allows larger batch sizes and faster iteration

---

## 6. File Reference

| File | Purpose |
|------|---------|
| `wan_va/train.py` | Training loop, loss computation, optimizer setup |
| `wan_va/wan_va_server.py` | Inference server (i2va + streaming modes) |
| `wan_va/modules/model.py` | WanTransformer3D, FlexAttention mask, forward_train |
| `wan_va/modules/utils.py` | VAE/T5/Transformer loaders, streaming VAE wrapper |
| `wan_va/dataset/lerobot_latent_dataset.py` | Dataset with pre-extracted latents |
| `wan_va/utils/scheduler.py` | FlowMatchScheduler (add_noise, step, training_target) |
| `wan_va/utils/utils.py` | Grid ID generation, timestep sampling, async I/O |
| `wan_va/configs/` | Per-environment configs (robotwin, demo, franka) |
| `wan_va/distributed/` | FSDP sharding, activation checkpointing |
