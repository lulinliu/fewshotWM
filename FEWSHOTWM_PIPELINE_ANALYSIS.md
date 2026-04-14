# fewshotWM (LingBot-VA) Pipeline 深度分析

> 目的：把 `fewshotWM` 仓库里 LingBot-VA 的端到端 pipeline 摸清楚，重点回答"**latent 到底是怎么拼的**"，并把它和我们 Future World Model (少量 human teleop demo → 生成增广数据 → fine-tune VLA) 的 motivation 对齐。
>
> 本文档基于对下列文件的实际代码阅读（不是猜测）：
> - [wan_va/modules/model.py](wan_va/modules/model.py)
> - [wan_va/train.py](wan_va/train.py)
> - [wan_va/wan_va_server.py](wan_va/wan_va_server.py)
> - [wan_va/dataset/lerobot_latent_dataset.py](wan_va/dataset/lerobot_latent_dataset.py)
> - [wan_va/utils/scheduler.py](wan_va/utils/scheduler.py)
> - [wan_va/configs/](wan_va/configs/)
> - [propose/](propose/)
> - [DESIGN_DOC.md](DESIGN_DOC.md)
> - [inference_pipeline_diagram.py](inference_pipeline_diagram.py)
> - **[.worktrees/droid-object-condition/wan_va/modules/model.py](.worktrees/droid-object-condition/wan_va/modules/model.py)** ← 真正加了 object/arm condition 的版本
> - **[.worktrees/droid-object-condition/wan_va/dataset/lerobot_latent_dataset.py](.worktrees/droid-object-condition/wan_va/dataset/lerobot_latent_dataset.py)**
>
> ## ⚠️ 版本说明（重要！）
>
> 仓库里其实存在**两个版本的 WAM**，跨度不小：
>
> | 版本 | 路径 | 行数 | 状态 | token 组数 |
> |---|---|---|---|---|
> | **Base** | [wan_va/modules/model.py](wan_va/modules/model.py) | 903 | 仓库主目录，公开 LingBot-VA 的基线 | **4 组** (noisy_V, clean_V, noisy_A, clean_A) |
> | **Object/Arm Condition**（我们真正在做的） | [.worktrees/droid-object-condition/wan_va/modules/model.py](.worktrees/droid-object-condition/wan_va/modules/model.py) | 1157 | git worktree，正在开发中 | **6 组**（不带 arm）或 **7 组**（带 arm） |
>
> Base 版本只是 "video + action" 的 AR-diffusion，没有显式 target grounding。Worktree 版本在 sequence 里额外加了 **object condition token**（target 物体的 VAE latent + visibility/confidence）和可选的 **arm condition token**（机械臂外观的 VAE latent）。这是对 "few-shot 家庭适配" 真正有用的那一支。
>
> 本文档 §3 的 latent 拼接分析会**同时覆盖两个版本**，并把 worktree 的 object/arm 改动单独列成 §3.7。如果你只想看我们真正在做的方案，直接跳到 §3.7。

---

## 0. 我们的 Motivation 与这份代码的关系

**我们要解决的问题**：VLA 系统落地到真实家庭时，需要解决 *last-mile adaptation*。真实家庭里的布局、物体、交互方式跟 VLA 训练分布不一致，而我们又不可能穷尽性地收集 demo。所以我们想：**只给少量 human teleop 作为监督 → 用 World Action Model (WAM) 生成增广数据 → 拿增广数据 fine-tune VLA → 看目标家庭环境里的性能有没有提升**。

**`fewshotWM` 仓库里实际提供的是什么**：LingBot-VA — 一个 **AR-Diffusion 框架**，把 *world modeling*（预测未来视频帧）和 *action inference*（预测机器人动作）**在同一个 transformer 里联合建模**。核心设计：视频 latent 先被"想象"出来，动作 token 再 attend 到想象出来的视频，从而做到 "先想象世界将是什么样 → 再决定动作"。

**对应关系**：
- `LingBot-VA` 的 **WanTransformer3D** ≈ 我们 Future WM motivation 里的 **WAM**（World Action Model）
- `i2va` 推理模式（单张首帧图 + text prompt → 完整 video + action trajectory）≈ 我们想用的 **data augmentation generator**
- `server` 推理模式（实时观察流 + KV cache → 动作）≈ 直接把 WAM 当 policy 用
- `propose/` 目录（VLM + SAM3）≈ 给 demo / 增广数据打上 semantic target 标注（"drawer handle" 这种）
- 仓库里 **目前没有**一个显式的"用 WAM 生成的数据去 fine-tune 一个独立 VLA"的 loop — 这正是我们 Future WM project 要加上去的那一层

---

## 1. 整体 Pipeline 一句话概览

```
┌────────────┐   ┌──────────────────┐   ┌───────────────┐   ┌──────────────┐
│  Propose   │──▶│  WAM (LingBot-VA)│──▶│ WAM Inference │──▶│ Eval / 反哺  │
│ VLM + SAM3 │   │   Training       │   │ i2va / server │   │ VLA 适配(★)  │
└────────────┘   └──────────────────┘   └───────────────┘   └──────────────┘
   语义标注         Flow-matching 训练     迭代去噪生成        少量 demo
   target mask     video+action joint     video→action        fine-tune
```

其中 (★) 这一步是**我们自己要加的部分**，仓库目前止步于"训出 WAM + 在 RoboTwin/DROID 上评测"。

---

## 2. Stage-by-Stage 细节

### 2.1 Stage A — Propose：VLM + SAM3 打语义标

**位置**：[propose/](propose/) 

**干什么**：用 Qwen3-VL 读 DROID 的外部相机帧，输出 *manipulated_target* (如 "drawer handle") 和 *sam_target* (如 "drawer")，然后用 SAM3 做实际分割。

**关键文件**：
- [propose/vlm_sam3_target_object_on_compare_view.py](propose/vlm_sam3_target_object_on_compare_view.py) — 对 paired exterior view 做 VLM+SAM3
- [propose/DESIGN_dual_target_pipeline.md](propose/DESIGN_dual_target_pipeline.md) — 为什么要拆 `manipulated_target` 和 `sam_target` 两个字段（前者是语义正确的，后者是 SAM3 友好的）
- [propose/compare_subset.py](propose/compare_subset.py) / [propose/make_compare_subset.py](propose/make_compare_subset.py) — 挑外部视角对

**输出**：`{manipulated_target, sam_target, target_type, reason}` JSON + mask。

**对 Future WM 的意义**：这是把 "任意家庭场景里的 free-form instruction" → "可被模型使用的 grounded semantic token" 的前置关键步骤。如果我们的 human demo 来自 free-form 家庭环境，很可能要用类似的 VLM+SAM pipeline 给 few-shot demo 打标 + 给增广场景重打标。

---

### 2.2 Stage B — WAM 训练

**入口**：[wan_va/train.py](wan_va/train.py)

**数据来源**：[wan_va/dataset/lerobot_latent_dataset.py:286](wan_va/dataset/lerobot_latent_dataset.py#L286) 的 `__getitem__`

**注意**：训练时 VAE 和 T5 都 **不** 在线做，全是离线预抽好的 `.pth` latent cache (见 `dino_cache/`, `qwen_cache/`, `lingbotVA_base_ckpt/` 等目录)。训练本身只跑 transformer。

**Dataset `__getitem__` 返回字段**（见 DESIGN_DOC §3.2）：

| 字段 | shape | 含义 |
|---|---|---|
| `latents` | `[48, F, H, W]` | VAE latent (48 channel, per-channel normalized; 多相机沿 W 维 cat) |
| `text_emb` | `[L, 4096]` | T5 embedding (10% 概率换成空 prompt → CFG dropout) |
| `actions` | `[30, F, N=8, 1]` | quantile 归一化后的 action，每 frame 有 N=8 sub-step |
| `actions_mask` | `[30, F, N, 1]` | bool mask，标哪些 action channel 有效 |

**Flow Matching 加噪**（[wan_va/train.py:166-216](wan_va/train.py#L166-L216)，`_add_noise`）：
- **每一帧独立采 timestep**（不是整 batch 同一个 t）：`t_f ~ Uniform(0, 1)`
- `noisy = (1 - σ_f) * clean + σ_f * noise`
- **目标** = `noise - clean`（velocity，Flow Matching 的监督信号）
- 视频和动作用**两套独立 scheduler**：
  - 视频 `snr_shift = 5.0`
  - 动作 `snr_shift = 1.0`
- **Noisy conditioning** (仅视频，50% 概率)：即使是"clean" 的 condition video 也会被轻微加噪 (`t ∈ [0.5, 1.0]`)。作用：防止模型 train 时依赖完美 context，inference 时 AR roll-out 误差累积时更 robust。

**训练 step**（[wan_va/train.py:296-328](wan_va/train.py#L296-L328)）：
```
load batch → _add_noise → _prepare_input_dict → model.forward_train
           → compute_loss (video MSE + action MSE × mask, Flow-Match 权重)
           → backward → FSDP allreduce → AdamW step
```

**优化配置**：AdamW (fused), lr 1e-5 (robotwin) / 1e-4 (demo), grad-clip 2.0, bf16 FSDP + activation checkpointing。50k 步级别。

---

### 2.3 Stage C — WAM 推理

**入口**：[wan_va/wan_va_server.py](wan_va/wan_va_server.py)

两种模式：

#### Mode 1 — `i2va` (Image-to-Video-Action)
- **输入**：每个相机一张 256×256 RGB 首帧 + task prompt
- **输出**：整段 trajectory（video latent + action）
- **流程**：
  1. Reset：清 KV cache，T5 encode prompt
  2. VAE encode 首帧 → `init_latent [1, 48, 1, 16, 32]`
  3. 对每个 chunk（默认 4 帧一个 chunk）做：
     - **Video denoising 5 步**（Flow-match）。首个 chunk 把 frame-0 的 noisy latent 直接 override 成 `init_latent`，并把 frame-0 的 timestep 置 0 → 从 noise schedule 的角度这帧就是"完全 clean"的 condition。
     - **Action denoising 10 步**（复用 video 的 KV cache）
     - 更新 KV cache，进入下一 chunk
  4. Action 做 inverse quantile norm → 送给 controller；video latent 可选 VAE decode

#### Mode 2 — `server` (Online streaming)
- **输入**：持续的观察流（每步新相机帧 + proprioception）
- **流程**：每 step `compute_kv_cache`（把真实观察塞进 cache）→ `infer`（从纯噪声出发去噪下一 chunk 的 video+action）→ 把 action 发给控制器
- **跟 i2va 的根本区别**：不是只靠 frame-0 自回归，而是不断把**真实观察**灌进去；KV cache 滚动窗口 `attn_window = 30` chunks。

**Inference hyper-params**（[DESIGN_DOC.md §4.4](DESIGN_DOC.md)）：

| 参数 | 值 |
|---|---|
| `frame_chunk_size` | 4 |
| `action_per_frame` | 8 |
| `attn_window` | 30 |
| video denoise steps | 5 |
| action denoise steps | 10 |
| CFG (video) | 5.0 |
| CFG (action) | 1.0 |

**First-frame 图像条件是怎么塞进去的**：见 [wan_va/wan_va_server.py:520-531](wan_va/wan_va_server.py#L520-L531) — 并不是 channel-cat，也不是专门的 image cross-attention，而是**直接把 `noisy_latent[:, :, 0:1]` 覆写成 `init_latent`，并把这一帧的 timestep 置零**。这样在 FlexAttention 的 causal mask 里，frame-0 就自然扮演 "clean condition frame" 的角色（noise_id = 1 的那条路径）。

---

### 2.4 Stage D — 评测

**位置**：[evaluation/](evaluation/) (主要是 RoboTwin)

用 RoboTwin-2.0 模拟器跑 trained WAM，用 propose 阶段的 mask 做 semantic grounding，算 success rate。

---

## 3. ⭐ 核心：WanTransformer3D 架构 & Latent 到底怎么拼

> **这一节是整份分析的重点，也是你问的关键。**

### 3.1 Backbone 基本信息

- **模型**：`WanTransformer3D`，定义在 [wan_va/modules/model.py:595-649](wan_va/modules/model.py#L595-L649)
- **层数**：30 层
- **Head**：24 heads × head_dim 128 → `inner_dim = 3072`
- **Block 结构**：`Self-Attn → Cross-Attn(text) → FFN`
- **FFN dim**：14336
- **位置编码**：3D RoPE（作用在 `frame / height / width` 三个 grid 上，`type` 字段只参与 mask 不参与 RoPE）

### 3.2 Latent 拼接方式：四组 token 沿 sequence 维拼接

**铁证**（[wan_va/modules/model.py:712-724](wan_va/modules/model.py#L712-L724)）：

```python
latent_hidden_states           = self._input_embed(latent_dict['noisy_latents'], 'latent')
action_hidden_states           = self._input_embed(action_dict['noisy_latents'], 'action')
text_hidden_states             = self._input_embed(latent_dict["text_emb"],      'text')

condition_latent_hidden_states = self._input_embed(latent_dict['latent'], 'latent')
condition_action_hidden_states = self._input_embed(action_dict['latent'], 'action')

hidden_states = torch.cat([latent_hidden_states,            # 1. 带噪 video
                           condition_latent_hidden_states,  # 2. clean video (condition)
                           action_hidden_states,            # 3. 带噪 action
                           condition_action_hidden_states], # 4. clean action (condition)
                          dim=1)                            # ← 沿 sequence 轴拼
```

**也就是说**：

```
┌──────────────── hidden_states (一个单一的 transformer 序列) ────────────────┐
│                                                                              │
│  [ noisy_video_tokens │ clean_video_tokens │ noisy_action_tokens │ clean_action_tokens ]
│      (待去噪)            (condition)          (待去噪)              (condition)
│      noise_id=0          noise_id=1           noise_id=0            noise_id=1
│       shape L1            shape L2             shape L3              shape L4
│                                                                              │
└──────────────────────────────────────────────────────────────────────────────┘
                                       │
                                       ▼
                                 pad 到 128 的整数倍
                                       │
                                       ▼
                              30 层 Transformer blocks
                                       │
                                       ▼
            split 回四组 → proj_out (video 头) / action_proj_out (action 头)
```

**特别注意的几点**：

1. **"拼"的是 sequence 维，不是 channel 维**。四组 token 都先被各自的 embedder 投到 `inner_dim = 3072`，然后沿 `dim=1` 拼起来，合成一个大 sequence 进 transformer。**这不是 channel-cat 式的 I2V 条件注入**（比如 SVD、CogVideoX-I2V 那种把 condition latent cat 到输入通道）。

2. **每一组 token 的嵌入方式**（[wan_va/modules/model.py:671-687](wan_va/modules/model.py#L671-L687), `_input_embed`）：

   | 输入类型 | 原始 shape | 操作 | 出 shape |
   |---|---|---|---|
   | `latent` (video) | `[B, 48, F, H, W]` | `rearrange 'b c (f p1) (h p2) (w p3) -> b (f h w) (c p1 p2 p3)'` with `p1=1, p2=2, p3=2`，再过一个 Linear `192→3072` | `[B, F·(H/2)·(W/2), 3072]` |
   | `action` | `[B, 30, F, N=8, 1]` | `rearrange 'b c f h w -> b (f h w) c'`，再过 Linear `30→3072` | `[B, F·N, 3072]` |
   | `text` | `[B, L, 4096]` | text_embedder 投影 | `[B, L, 3072]` |

3. **text 不参与拼接！它走 cross-attention**。text_emb 只在每个 block 的 cross-attention 里作为 K/V 被 query，**不和四组视觉/动作 token 拼在 hidden_states 里**。这跟 Wan/DiT 家族一致。

4. **"第五组" padding tokens**：为了满足 FlexAttention 的 block-size 要求，最终序列会 pad 到 128 的整数倍（[model.py:752-757](wan_va/modules/model.py#L752-L757)），split 的时候会把 padded_length 一起 split 出去（[model.py:759-763](wan_va/modules/model.py#L759-L763)）。

### 3.3 具体 tensor shape 走一遍

拿 demo 配置 `B=1, F=4, H=16, W=32, N=8`：

| 阶段 | tensor | shape |
|---|---|---|
| 输入 noisy_video | `latent_dict['noisy_latents']` | `[1, 48, 4, 16, 32]` |
| 输入 clean_video | `latent_dict['latent']` | `[1, 48, 4, 16, 32]` |
| 输入 noisy_action | `action_dict['noisy_latents']` | `[1, 30, 4, 8, 1]` |
| 输入 clean_action | `action_dict['latent']` | `[1, 30, 4, 8, 1]` |
| patch embed 后 noisy_video | `latent_hidden_states` | `[1, 4·8·16, 3072] = [1, 2048, 3072]`|
| patch embed 后 clean_video | `cond_latent_hidden_states` | `[1, 2048, 3072]` |
| embed 后 noisy_action | `action_hidden_states` | `[1, 4·8, 3072] = [1, 32, 3072]` |
| embed 后 clean_action | `cond_action_hidden_states` | `[1, 32, 3072]` |
| **cat 后** | `hidden_states` | **`[1, 2048 + 2048 + 32 + 32, 3072] = [1, 4160, 3072]`** |
| pad 到 128 | `hidden_states` | `[1, 4224, 3072]` |
| 30 层 transformer 后 | `hidden_states` | `[1, 4224, 3072]` |
| split 回四组 | `[L1, L2, L3, L4, pad]` | `[2048, 2048, 32, 32, 64]` |
| video 头 proj_out | `latent_hidden_states` | 先 `[1, 2048, 3072] → [1, 2048, 192]` 再 rearrange 回 `[1, 48, F, H, W]` |
| action 头 action_proj_out | `action_hidden_states` | `[1, 32, 3072] → [1, 32, 30]` 再 rearrange 回 `[1, 30, 4, 8, 1]` |

### 3.4 为什么要这么拼？FlexAttention 因果 mask 在干什么

**Grid ID 生成**（[wan_va/modules/model.py:104-128](wan_va/modules/model.py#L104-L128)）：

每个 token 带一个 4D id `(frame_id, h_id, w_id, type_id)`：

```python
latent_frame_id = arange(L_F)                     # 0,1,2,3
action_frame_id = arange(A_F)                     # 0,1,2,3
frame_ids = cat([
    latent_frame_id // chunk_size * 2,            # video 拿偶数 frame_id
    latent_frame_id // chunk_size * 2,            # clean video 同
    action_frame_id // chunk_size * 2 + 1,        # action 拿奇数 frame_id
    action_frame_id // chunk_size * 2 + 1,        # clean action 同
])
noise_ids = cat([zeros, ones, zeros, ones])       # 0 = noisy, 1 = clean
```

**结果**：在 "虚拟时间轴" 上，token 顺序是

```
时间:  V_chunk0   A_chunk0   V_chunk1   A_chunk1   V_chunk2   A_chunk2   ...
fid :     0          1          2          3          4          5       ...
```

**FlexAttention 三条 mask 规则**（[model.py:154-201](wan_va/modules/model.py#L154-L201)）：

| Q → K | 规则 | 直觉 |
|---|---|---|
| clean → clean | `fid_kv ≤ fid_q` | condition token 能看见所有过去 condition |
| noisy → clean | `fid_kv < fid_q` | 带噪 token 能看过去的 condition，但看不见自己对应的 clean（防 info leak） |
| noisy → noisy | `fid_kv == fid_q` | 带噪 token 只能和同 chunk 的带噪 token 互看 |
| 全部 | `|fid_q - fid_kv| ≤ window_size` | 滑动窗口 |
| 全部 | 同 batch | 批次隔离 |

**这三条规则合起来做到的效果**：
- `A_t` 可以 attend 到 `V_t`（因为 V_t 的 frame_id 比 A_t 小），所以 **action 能看到同步骤的 video 预测** → "先想象世界 → 再决定动作"。
- `V_t` 看不到 `A_t`（V_t frame_id 更小），所以 **世界建模不会作弊偷看动作**。
- `V_{t+1}` 可以 attend 到 `A_t`，所以 **下一帧 video 依赖当前动作**。
- `noisy → noisy` 只在 chunk 内互通，避免"同样带噪的两个 chunk 互相瞎指导"。

这套 mask 本质上是把 *世界模型* 和 *策略* **编织在同一个 transformer sequence 里**，靠 mask 而不是靠两个独立网络来强制因果顺序。

### 3.5 timestep 怎么注入

- **两个独立 timestep embedder**（[model.py:628-635](wan_va/modules/model.py#L628-L635)）：`condition_embedder` (video) 和 `condition_embedder_action` (action)。两者 deep-copy 出来后独立更新。
- 每帧有自己的 timestep（和 noise schedule 对应），所以 `temb / timestep_proj` 的 shape 是 `[B, L, 6, C]`，6 是 `(shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa)`——经典 adaLN-zero 那一套，用在 self-attn 和 cross-attn 的 modulation 上。
- text 在 cross-attention 里被 query，**不被 timestep modulate**。

### 3.7 ⭐⭐ Worktree 版本：Object / Arm Condition 怎么接进 sequence

**位置**：[.worktrees/droid-object-condition/wan_va/modules/model.py](.worktrees/droid-object-condition/wan_va/modules/model.py) (1157 行版)

**先把结论给出来**——worktree 里真正的 forward_train 拼接不是 4 组，而是：

```
不带 arm (6 组):
[ noisy_V │ clean_V │ object │ noisy_A │ clean_A │ pad ]
    0         1         2         3         4      5

带 arm (7 组):
[ noisy_V │ clean_V │ object │ arm │ noisy_A │ clean_A │ pad ]
    0         1         2       3       4         5      6
```

**铁证**在 [model.py:929-937](.worktrees/droid-object-condition/wan_va/modules/model.py#L929-L937)：

```python
hidden_state_parts = [
    latent_hidden_states,            # 0: noisy video
    condition_latent_hidden_states,  # 1: clean video
    object_hidden_states,            # 2: object condition
]
if arm_dict is not None:
    hidden_state_parts.append(arm_hidden_states)   # 3: arm (optional)
hidden_state_parts.extend([action_hidden_states,   # noisy action
                           condition_action_hidden_states])  # clean action
hidden_states = torch.cat(hidden_state_parts, dim=1)
```

#### 3.7.1 Object Condition 具体是什么

**数据来源**：从 lerobot 数据集里另一条视频流 `observation.images.object_rgb_high` 读 VAE latent。也就是说，object 不是 mask、不是 bbox、**是一段"只含目标物体"的 RGB 视频被 Wan VAE 编码后的 48-channel latent**（shape `[B, 48, F, H, W]`，和主 video 同分辨率）。

**额外元信息**：每一帧还带两个标量：
- `visibility` ∈ {0, 1}：这一帧里物体到底能不能看见（处理遮挡/出画）
- `confidence` ∈ [0, 1]：这一帧分割/检测的置信度

**embedding 细节**（[model.py:751-766](.worktrees/droid-object-condition/wan_va/modules/model.py#L751-L766)）：

```python
elif input_type == 'object':
    object_latents = latents["latents"]                             # [B, 48, F, H, W]
    hidden_states = rearrange(object_latents,
        'b c (f p1) (h p2) (w p3) -> b (f h w) (c p1 p2 p3)',
        p1=1, p2=2, p3=2)                                            # [B, F·(H/2)·(W/2), 192]
    # 把 visibility / confidence 按 token-per-frame 展开，作为 per-token 的额外 2 维
    visibility = torch.repeat_interleave(latents["visibility"], token_per_frame, dim=1)[..., None]
    confidence = torch.repeat_interleave(latents["confidence"], token_per_frame, dim=1)[..., None]
    hidden_states = torch.cat([hidden_states, visibility, confidence], dim=-1)  # [B, L, 192+2=194]
    hidden_states = self.object_patch_embedding_mlp(hidden_states)              # [B, L, 3072]
```

对应的 MLP（[model.py:682-685](.worktrees/droid-object-condition/wan_va/modules/model.py#L682-L685)）：

```python
self.object_patch_embedding_mlp = nn.Linear(
    in_channels * patch_size[0] * patch_size[1] * patch_size[2] + 2,  # ★ +2 for vis/conf
    inner_dim,
)
```

**关键点**：visibility / confidence 不是像 text 那样走 cross-attention，也不是像 timestep 那样走 adaLN modulation，而是**直接拼在 per-token feature vector 最后两个维度**上，让 linear 把它投到 `inner_dim`。这是最简单粗暴但也最有效的 per-token 条件注入方式。

#### 3.7.2 Arm Condition 具体是什么

**数据来源**：另一条视频流 `observation.images.arm_rgb` 的 VAE latent。通常就是一个只把机械臂渲染/抠出来的视频流。**这条是可选的**——由 config 里 `arm_video_key` 控制，默认 `None`（即不启用）。

**embedding**（[model.py:767-776](.worktrees/droid-object-condition/wan_va/modules/model.py#L767-L776)）：

```python
elif input_type == 'arm':
    arm_latents = latents["latents"]                                 # [B, 48, F, H, W]
    hidden_states = rearrange(arm_latents,
        'b c (f p1) (h p2) (w p3) -> b (f h w) (c p1 p2 p3)',
        p1=1, p2=2, p3=2)                                             # [B, L, 192]
    hidden_states = self.arm_patch_embedding_mlp(hidden_states)       # [B, L, 3072]
```

arm 的 MLP 没有额外 +2 维（[model.py:686-689](.worktrees/droid-object-condition/wan_va/modules/model.py#L686-L689)），因为它没有 visibility/confidence——机械臂默认始终可见。

#### 3.7.3 Object / Arm 在 mask 里是什么角色

**timestep 永远是 0**（[model.py:947-951, 967-971](.worktrees/droid-object-condition/wan_va/modules/model.py#L947-L971)）：

```python
object_time_steps = torch.zeros(...)   # 永不加噪
arm_time_steps    = torch.zeros(...)   # 永不加噪
```

**noise_id 永远是 1**（"clean condition"，[model.py:858-876](.worktrees/droid-object-condition/wan_va/modules/model.py#L858-L876)）：

```python
noise_id_parts = [
    torch.zeros_like(latent_frame_id),   # noisy video   → 0
    torch.ones_like(latent_frame_id),    # clean video   → 1
    torch.ones_like(object_frame_id),    # object        → 1 (★ 永远当 clean)
]
if arm_grid_id is not None:
    noise_id_parts.append(torch.ones_like(arm_frame_id))  # arm → 1 (★ 永远当 clean)
noise_id_parts.extend([
    torch.zeros_like(action_frame_id),   # noisy action  → 0
    torch.ones_like(action_frame_id),    # clean action  → 1
])
```

**这意味着**：
- Object / arm 在 FlexAttention 的 causal mask 里走的是 `clean → clean` / `noisy → clean` 这两条路径
- 它们是**纯粹的 condition**，模型只"看"它们，不"预测"它们（forward_train 输出里只取第 0 组 video 预测和第 3/4 组 action 预测，其余都丢掉，见 [model.py:1028-1033](.worktrees/droid-object-condition/wan_va/modules/model.py#L1028-L1033)）
- 它们**不会**跟 video/action 的 denoising timestep 耦合

#### 3.7.4 Frame ID：object / arm 和 video 同时刻

**[model.py:851-854](.worktrees/droid-object-condition/wan_va/modules/model.py#L851-L854)**：

```python
latent_frame_id = (latent_grid_id[:, 0, :] // chunk_size * 2).flatten().long()       # 偶数
object_frame_id = (object_grid_id[:, 0, :] // chunk_size * 2).flatten().long()       # 偶数
arm_frame_id    = (arm_grid_id[:, 0, :] // chunk_size * 2).flatten().long()          # 偶数
action_frame_id = (action_grid_id[:, 0, :] // chunk_size * 2 + 1).flatten().long()   # 奇数
```

**Object / arm 分配的是和 video 同样的偶数 frame_id**，而 action 拿奇数。所以因果顺序是：

```
时刻:  V0  O0  (A0)   V0  O0  (A0)   ...     ← V, O, arm 共享偶数 fid=0
fid :   0   0    1     0   0    1
         ↑───────↑
         同时刻的 V 和 O 互相可见 (clean→clean causal)
         A 可以 attend 到同时刻的 V 和 O
         V 和 O 看不到同时刻的 A (fid 更大)
```

也就是说 **object / arm 是和当前 chunk 的视频"并列"的 condition**，而不是放在 chunk 开头一次性灌进去的全局 condition。每一个视频 chunk 都有自己对应的 object / arm chunk。

#### 3.7.5 Tensor shape 具体展开（带 object，不带 arm 的情况）

| token 组 | tensor | shape |
|---|---|---|
| noisy_video | 输入 `[1, 48, 4, 16, 32]` → embed 后 `[1, 2048, 3072]` | L1 = 2048 |
| clean_video | 同上 | L2 = 2048 |
| **object** | 输入 `[1, 48, 4, 16, 32]` + vis/conf → embed 后 `[1, 2048, 3072]` | **L3 = 2048** |
| noisy_action | 输入 `[1, 30, 4, 8, 1]` → embed 后 `[1, 32, 3072]` | L4 = 32 |
| clean_action | 同上 | L5 = 32 |
| **cat 后** | `[1, 2048+2048+2048+32+32, 3072] = [1, 6208, 3072]` | 比 base 多了整整一组 video-sized tokens |
| pad 到 128 | `[1, 6272, 3072]` | |

带 arm 的话再加一组 `[1, 2048, 3072]`，总长变成 `[1, 8320, 3072]`（pad 后 8320）。

**所以加上 object 条件后，sequence length 基本翻倍**；再加 arm 就是 video 的 3 倍 + action。这对 FlexAttention 的计算量是个明显的 overhead，所以 window_size / chunk 的选择在 worktree 里会更敏感。

#### 3.7.6 Dataset 侧的改动

**新增字段**（[.worktrees/droid-object-condition/wan_va/dataset/lerobot_latent_dataset.py](.worktrees/droid-object-condition/wan_va/dataset/lerobot_latent_dataset.py)）：

- `object_dict`: `{latents [48,F,H,W], visibility [F], confidence [F], frame_ids}`
- `arm_dict` (optional): `{latents [48,F,H,W], frame_ids}`

**新辅助文件**：[.worktrees/droid-object-condition/wan_va/dataset/droid_object_utils.py](.worktrees/droid-object-condition/wan_va/dataset/droid_object_utils.py) —— 负责把 propose 阶段的 SAM3 mask 转成 object rgb 视频流、再抽 VAE latent，打通 Propose → Object Condition 的数据 pipeline。

**Config 控制点**：
- `config.object_video_key` 默认 `"observation.images.object_rgb_high"`
- `config.arm_video_key` 默认 `None`（不启用 arm）

**训练入口**（[.worktrees/droid-object-condition/wan_va/train.py](.worktrees/droid-object-condition/wan_va/train.py) 里 `_prepare_input_dict`）：`object_dict` / `arm_dict` 直接从 batch 透传进 input_dict，**完全不加噪**，因为它们是 clean condition。

#### 3.7.7 Inference 侧的改动

在 [.worktrees/droid-object-condition/wan_va/wan_va_server.py](.worktrees/droid-object-condition/wan_va/wan_va_server.py) 的 `_prepare_latent_input` 里新增了 `object_res_lst` / `arm_res_lst` 两个字段，推理时：
- 如果拿不到 visibility / confidence，默认全 1（当作物体始终可见）
- timesteps 恒定为 0
- KV cache 也新增了 `object_token_per_chunk` / `arm_token_per_chunk` 的槽位（[model.py:731-732](.worktrees/droid-object-condition/wan_va/modules/model.py#L731-L732)）

此外 `forward()` 的 dispatch 新增了 `object_mode` / `arm_mode` 两个 flag（[model.py:1051-1079](.worktrees/droid-object-condition/wan_va/modules/model.py#L1051-L1079)），用于推理时分别 embed 不同类型的 input 进 KV cache。

#### 3.7.8 为什么这么做 —— 和我们 motivation 的直接对应

Object condition 做的事情本质上是：**把 propose 阶段（VLM+SAM3）打出来的 target 物体的 appearance 信息，作为 grounded per-frame condition 塞给 WAM**。这跟我们的 motivation 对得非常紧：

1. **Few-shot 家庭适配最大的难点是 grounding**：同样一句 "put the mug in the cabinet"，在不同家里指的是完全不同的 mug 和 cabinet。只靠 text prompt 的 cross-attention 根本没法精确定位。
2. **Object condition 把 grounding 从 text 层级下推到 VAE latent 层级**：等于是给 WAM 塞了一个 "就是这个物体" 的视觉 anchor。WAM 在生成未来帧和未来动作时可以直接 attend 到这个 anchor。
3. **Arm condition 则把 embodiment 信息显式化**：因为我们的 target 环境里机械臂型号、外观、末端执行器可能都和训练数据不一样，显式给出 arm 的 appearance latent 有助于 domain adaptation。

所以 worktree 这一支**才是**真正面向"few-shot 家庭适配"的版本——base 那一支只是通用的 video-action 联合 diffusion。我之前只看了 base，漏掉了这个关键层，感谢你 catch 住。

---

### 3.6 训练 forward 完整流程对照表

```
[model.py:702-798] forward_train(input_dict):
    ├─ L712-719: _input_embed 四组 token + text
    ├─ L721-724: torch.cat([noisy_V, cond_V, noisy_A, cond_A], dim=1)  ← 关键
    ├─ L727-731: 生成 grid_id → rope() 得到 rotary_emb
    ├─ L733-750: 两套 timestep embed → temb / timestep_proj
    ├─ L752-757: pad 到 128 的倍数
    ├─ L759-763: 记录 split_list (后面切回四组)
    ├─ L765-772: FlexAttnFunc.init_mask(...) 编译 mask
    ├─ L774-779: 过 30 层 transformer blocks
    ├─ L780-787: adaLN scale/shift + norm_out
    ├─ L788   : torch.split 切回四组（丢掉 cond 和 pad）
    ├─ L789-792: proj_out  → video 预测
    └─ L793-796: action_proj_out → action 预测
```

---

## 4. 关键 file:line 索引

| 组件 | 位置 |
|---|---|
| **★ Latent 拼接**（四组 cat） | [wan_va/modules/model.py:721-724](wan_va/modules/model.py#L721-L724) |
| WanTransformer3D `__init__` | [wan_va/modules/model.py:595-649](wan_va/modules/model.py#L595-L649) |
| `_input_embed` (video patch / action / text) | [wan_va/modules/model.py:671-687](wan_va/modules/model.py#L671-L687) |
| `_time_embed` (video/action 分开) | [wan_va/modules/model.py:689-700](wan_va/modules/model.py#L689-L700) |
| `forward_train` | [wan_va/modules/model.py:702-798](wan_va/modules/model.py#L702-L798) |
| 推理 `forward` (w/ KV cache) | [wan_va/modules/model.py:800-884](wan_va/modules/model.py#L800-L884) |
| Transformer Block | [wan_va/modules/model.py:515-575](wan_va/modules/model.py#L515-L575) |
| FlexAttention mask 规则 | [wan_va/modules/model.py:154-201](wan_va/modules/model.py#L154-L201) |
| Grid id / noise id 生成 | [wan_va/modules/model.py:104-128](wan_va/modules/model.py#L104-L128) |
| Flow Match scheduler | [wan_va/utils/scheduler.py:5-122](wan_va/utils/scheduler.py#L5-L122) |
| 训练 `_add_noise` | [wan_va/train.py:166-216](wan_va/train.py#L166-L216) |
| 训练 `_prepare_input_dict` | [wan_va/train.py:218-247](wan_va/train.py#L218-L247) |
| 训练 step / loss | [wan_va/train.py:296-328](wan_va/train.py#L296-L328) |
| Dataset `__getitem__` | [wan_va/dataset/lerobot_latent_dataset.py:286-308](wan_va/dataset/lerobot_latent_dataset.py#L286-L308) |
| i2va 推理 denoise loop | [wan_va/wan_va_server.py:474-556](wan_va/wan_va_server.py#L474-L556) |
| First-frame 条件注入 (override) | [wan_va/wan_va_server.py:520-531](wan_va/wan_va_server.py#L520-L531) |
| streaming KV cache 更新 | [wan_va/wan_va_server.py:603-635](wan_va/wan_va_server.py#L603-L635) |
| Propose (VLM+SAM3) | [propose/vlm_sam3_target_object_on_compare_view.py](propose/vlm_sam3_target_object_on_compare_view.py) |
| Propose 设计文档 | [propose/DESIGN_dual_target_pipeline.md](propose/DESIGN_dual_target_pipeline.md) |
| 总体设计文档 | [DESIGN_DOC.md](DESIGN_DOC.md) |
| 推理流程图（matplotlib） | [inference_pipeline_diagram.py](inference_pipeline_diagram.py) |

---

## 5. 回到我们 Future WM 的 motivation：对齐 / 差距 / 可用性

### 5.1 可以直接复用的部分

- **WanTransformer3D + i2va 推理**：这就是我们 WAM 的最直接原型。给一张家庭场景首帧图 + "Pick up the mug on the table" 这种 prompt → 输出完整 video latent + action trajectory。这天然是一个 data augmentation generator。
- **Noisy conditioning (50%) 的设计**：对 AR roll-out 的鲁棒性有帮助，意味着 WAM 在生成长 horizon 数据时不会崩得太快。
- **Propose 阶段 VLM+SAM3**：把任意家庭场景的 free-form instruction → 可 grounded 的 target mask。对我们"few demo → 增广到整个家庭"非常有用。
- **Streaming server 模式**：如果要把 WAM 直接拿来做 policy，这是现成的 real-time inference 基础设施。

### 5.2 目前仓库**没有**做、但 Future WM 要加的部分

1. **"拿 WAM 生成数据再 fine-tune 独立 VLA" 的 loop** 仓库里没有实现。现在的评测是直接评 LingBot-VA 自己的 success rate。我们要：
   - 定义一个 VLA（可以是 LingBot-VA 的 action head 单独用，或是外部的 π0、OpenVLA 等）
   - 写一个 pipeline：`few_demo → WAM.i2va 扩展出 N 条 trajectory → 当成 imitation data → fine-tune VLA → 在目标家庭 eval`
2. **Few-shot adaptation 的 WAM 本身的适配**：LingBot-VA 是在大规模 droid/robotwin 上 train 的，没有"给 5 条 demo 就能就地 adapt WAM 自己"的机制。我们可能要加 LoRA 或类似的 post-train 路径，让 WAM 在目标家庭先快速 adapt 再去生成。
3. **Domain gap 评测**：现在评测是 RoboTwin 同分布。我们要定义 *源域 → 目标家庭* 的分布迁移评测，才能量化 last-mile adaptation 的效果。
4. **生成数据质量筛选**：WAM roll-out 会漂，需要一套"哪些生成的 trajectory 可信 / 可以被 VLA 学"的打分机制（rollout 失败判别、RM、或 self-consistency 过滤）。

### 5.3 一些值得继续挖的 / 不确定的地方

- **每帧独立 timestep** 的训练方式，是否足以让 i2va 在 roll-out 到 30+ chunk 时仍然稳定？仓库里 i2va 的实际长 horizon 表现没有在代码里直接给数据。
- **Video CFG = 5.0, Action CFG = 1.0** 的经验值组合对我们新场景是否最优需要扫。
- **`used_action_channel_ids`** 这一层在 [configs/](wan_va/configs/) 里每个环境都不一样（demo 只用 6 个维度，robotwin 是 30 维），迁移到新机器人时 action 维度语义要仔细对齐。
- **Noise id 标签和 grid id 中的 type 字段**：代码里 `type` 字段只在 mask 中被用，**不参与 RoPE**。这是个容易看错的点。
- **KV cache 的 window = 30 chunks** 在长 horizon 家庭任务（比如整理餐桌 100+ 步）下会不会不够，需要验证。

---

## 6. 一句话结论

> **Base 版** LingBot-VA 通过把 `[noisy_V, clean_V, noisy_A, clean_A]` **四组 token 沿 sequence 维拼成一个序列**，再用 FlexAttention 三条因果 mask（`clean→clean` causal / `noisy→clean` strict causal / `noisy→noisy` self-chunk）在单个 30 层 transformer 里同时实现世界建模和动作预测的因果耦合。text 走 cross-attention 不参与 sequence 拼接；first-frame 图像条件靠 override 第 0 帧 noisy latent + 把该帧 timestep 置零实现。
>
> **Worktree `droid-object-condition` 版** 在此之上**追加两组 condition token**：`[noisy_V, clean_V, object, (arm), noisy_A, clean_A]`。其中 object 是 "目标物体的 RGB 视频流" 过 Wan VAE 得到的 48-channel latent，外加 `visibility / confidence` 两个 per-token 标量拼在 feature 末尾；arm 是 "机械臂 RGB 视频流" 的 VAE latent（可选）。两者 **timestep 恒为 0、noise_id 恒为 1**，永远被当 clean condition，和主 video 共享同一偶数 frame_id，从而能和每个 chunk 的 video 并列起来给 action 做 attend 的 grounding。这才是对我们 **few-shot 家庭适配** 真正关键的设计点——它把 propose (VLM+SAM3) 输出的 semantic target 以 VAE latent 的粒度直接注入 WAM。**"用 WAM 生成数据 fine-tune 独立 VLA + 少量 demo 就地 adapt WAM"** 这一闭环在两个版本中都**还没实现**，是我们要补的关键部分。
