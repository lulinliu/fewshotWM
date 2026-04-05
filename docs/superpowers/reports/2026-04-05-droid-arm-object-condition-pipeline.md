# DROID Arm + Object Condition Pipeline

This note explains the current arm-conditioned and object-conditioned DROID pipeline as implemented in code today. It is meant to clarify:

- how `object` and `arm` conditions are constructed in the dataset
- how they are converted into latent/token streams
- how they enter training
- how they enter inference
- what is self-attended vs cross-attended
- what the causal mask is actually doing

All statements below are grounded in the current code under `wan_va/`.

## 1. High-Level Picture

The model does **not** fuse everything into one image tensor.

Instead, it uses four logical streams:

1. Main visual stream:
   - `cam_high`
   - `cam_wrist`
2. Object condition stream:
   - `object_rgb_high`
3. Arm condition stream:
   - `arm_rgb_high`
4. Action stream:
   - 7D action tensor after DROID-specific conversion

Text is a separate conditioning signal and enters through cross-attention.

At a high level, the model input is:

\[
\mathcal{S}
=
[\tilde{Z}^{\text{main}},\; Z^{\text{main}},\; Z^{\text{obj}},\; Z^{\text{arm}},\; \tilde{Z}^{\text{act}},\; Z^{\text{act}}]
\]

where:

- \(\tilde{Z}^{\text{main}}\): noisy main video tokens
- \(Z^{\text{main}}\): clean main video condition tokens
- \(Z^{\text{obj}}\): clean object-condition tokens
- \(Z^{\text{arm}}\): clean arm-condition tokens
- \(\tilde{Z}^{\text{act}}\): noisy action tokens
- \(Z^{\text{act}}\): clean action condition tokens

This sequence is processed by self-attention (`attn1`).  
Text is processed separately and injected through cross-attention (`attn2`).

## 2. Data Construction

### 2.1 Main visual streams

The DROID config defines two observation cameras:

- `observation.images.cam_high`
- `observation.images.cam_wrist`

Code:

- [`wan_va/configs/va_droid_cfg.py`](../../wan_va/configs/va_droid_cfg.py)

Relevant fields:

```python
va_droid_cfg.obs_cam_keys = [
    'observation.images.cam_high',
    'observation.images.cam_wrist',
]
va_droid_cfg.object_video_key = 'observation.images.object_rgb_high'
va_droid_cfg.arm_video_key = None
```

For the arm-conditioned variant:

- [`wan_va/configs/va_droid_arm_cfg.py`](../../wan_va/configs/va_droid_arm_cfg.py)

```python
va_droid_arm_cfg.arm_video_key = "observation.images.arm_rgb_high"
```

### 2.2 Object condition video

The original conversion script builds `object_rgb_high` by masking the selected exterior camera view:

- [`wan_va/scripts/convert_droid_tacc_to_lerobot.py`](../../wan_va/scripts/convert_droid_tacc_to_lerobot.py)
- [`wan_va/dataset/droid_object_utils.py`](../../wan_va/dataset/droid_object_utils.py)

The object RGB is:

\[
I^{\text{obj}}_t = I^{\text{high}}_t \odot M^{\text{obj}}_t
\]

where:

- \(I^{\text{high}}_t\): `cam_high` RGB frame at time \(t\)
- \(M^{\text{obj}}_t\): binary object mask

Implementation:

```python
binary_mask = (mask > 0).astype(rgb.dtype)
return rgb * binary_mask
```

Code:

- [`wan_va/dataset/droid_object_utils.py:110`](../../wan_va/dataset/droid_object_utils.py)

### 2.3 Object visibility and confidence

Object condition carries two extra scalars per frame:

- `visibility`
- `confidence`

The implementation is:

\[
\text{visibility}_t =
\begin{cases}
1 & \text{if foreground area} > 0 \\
0 & \text{otherwise}
\end{cases}
\]

\[
\text{area\_fraction}_t = \frac{|M_t|}{HW}
\]

\[
\text{compactness}_t = \frac{|M_t|}{A(\text{bbox}(M_t))}
\]

\[
\text{confidence}_t = \text{clip}\left(\sqrt{\text{area\_fraction}_t \cdot \text{compactness}_t}, 0, 1\right)
\]

Code:

- [`wan_va/dataset/droid_object_utils.py:117`](../../wan_va/dataset/droid_object_utils.py)

This metadata is written into:

- `meta/object_condition.jsonl`

via:

- [`wan_va/scripts/convert_droid_tacc_to_lerobot.py:201`](../../wan_va/scripts/convert_droid_tacc_to_lerobot.py)

### 2.4 Arm condition video

The arm stream is added later as an augmentation on top of an existing LeRobot dataset:

- [`wan_va/scripts/augment_lerobot_with_arm_stream.py`](../../wan_va/scripts/augment_lerobot_with_arm_stream.py)

It copies the original dataset and writes:

- `observation.images.arm_rgb_high`

using the same masking rule:

\[
I^{\text{arm}}_t = I^{\text{high}}_t \odot M^{\text{arm}}_t
\]

Important design choice:

- `arm` does **not** carry `visibility` or `confidence`
- only the masked arm RGB stream is added

## 3. Latent Extraction

Latents are extracted for all video keys:

- main cameras
- object stream
- arm stream

Code:

- [`wan_va/scripts/extract_lerobot_latents.py`](../../wan_va/scripts/extract_lerobot_latents.py)

Each video segment is VAE-encoded into normalized latents:

\[
Z = \text{Normalize}(\mu_{\text{VAE}}(I))
\]

Object and arm streams additionally get frame metadata:

- `frame_ids`
- `source_frame_ids`

For object and arm this uses:

\[
\text{source\_frame\_ids} = [s,\; s+1,\; s+5,\; s+9,\; \dots]
\]

where \(s\) is the segment start frame.

Code:

- [`wan_va/scripts/extract_lerobot_latents.py:182`](../../wan_va/scripts/extract_lerobot_latents.py)
- [`wan_va/scripts/extract_lerobot_latents.py:275`](../../wan_va/scripts/extract_lerobot_latents.py)

## 4. Dataset Loader Semantics

The main dataset class is:

- [`wan_va/dataset/lerobot_latent_dataset.py`](../../wan_va/dataset/lerobot_latent_dataset.py)

### 4.1 Main video latent concat

The two observation cameras are encoded separately and then concatenated along the **width** axis:

\[
Z^{\text{main}}_t = \text{Concat}_{W}(Z^{\text{high}}_t,\; Z^{\text{wrist}}_t)
\]

Implementation:

```python
cat_latent = torch.cat(latent_lst, dim=2)
```

after rearranging each view to `f h w c`.

Code:

- [`wan_va/dataset/lerobot_latent_dataset.py:249`](../../wan_va/dataset/lerobot_latent_dataset.py)

This is why the model is **already trained as dual-view**.  
Inference producing two views is not a mismatch; it is the intended geometry.

### 4.2 Object condition dict

The loader returns:

\[
\text{object\_dict} =
\{
\text{latents},\;
\text{visibility},\;
\text{confidence},\;
\text{frame\_ids}
\}
\]

Code:

- [`wan_va/dataset/lerobot_latent_dataset.py:280`](../../wan_va/dataset/lerobot_latent_dataset.py)

### 4.3 Arm condition dict

The loader returns:

\[
\text{arm\_dict} =
\{
\text{latents},\;
\text{frame\_ids}
\}
\]

Code:

- [`wan_va/dataset/lerobot_latent_dataset.py:299`](../../wan_va/dataset/lerobot_latent_dataset.py)

### 4.4 Text

Text embeddings are loaded from latent payloads and optionally replaced by `empty_emb` for CFG dropout:

\[
E_{\text{text}} =
\begin{cases}
E_{\emptyset} & \text{with probability } p_{\text{cfg}} \\
E_{\text{task}} & \text{otherwise}
\end{cases}
\]

Code:

- [`wan_va/dataset/lerobot_latent_dataset.py:270`](../../wan_va/dataset/lerobot_latent_dataset.py)

### 4.5 DROID action conversion

The training model uses `action_dim = 7`.

For legacy 30D DROID shards, the loader converts action/state to:

\[
a_t = [x_t,\; y_t,\; z_t,\; r_x,\; r_y,\; r_z,\; g_t]
\]

Specifically:

\[
g_t = \text{action}_{t, 28}
\]

when width \(\ge 29\).

Code:

- [`wan_va/dataset/lerobot_latent_dataset.py:324`](../../wan_va/dataset/lerobot_latent_dataset.py)

Then quantile normalization is applied:

\[
\hat{a} = 2 \cdot \frac{a - q_{01}}{q_{99} - q_{01} + \epsilon} - 1
\]

Code:

- [`wan_va/dataset/lerobot_latent_dataset.py:354`](../../wan_va/dataset/lerobot_latent_dataset.py)

## 5. Training Input Assembly

Training input assembly happens in:

- [`wan_va/train.py`](../../wan_va/train.py)

The trainer adds noise to:

- main video latent stream
- action stream

and then packs:

```python
input_dict = {
    'latent_dict': latent_dict,
    'object_dict': object_dict,
    'action_dict': action_dict,
    'chunk_size': torch.randint(1, 5, (1,)).item(),
    'window_size': torch.randint(4, 65, (1,)).item(),
}
if "arm_dict" in batch_dict:
    input_dict["arm_dict"] = batch_dict["arm_dict"]
```

Code:

- [`wan_va/train.py:247`](../../wan_va/train.py)

So training explicitly supports:

- object-only
- object+arm

depending on whether `arm_dict` exists in the batch.

## 6. Tokenization and Embedding in the Transformer

The main model is:

- [`wan_va/modules/model.py`](../../wan_va/modules/model.py)

### 6.1 Separate projection heads

There are distinct projection heads for:

- main visual patches
- object condition patches
- arm condition patches
- actions
- text

Code:

- [`wan_va/modules/model.py:622`](../../wan_va/modules/model.py)

Formally:

\[
h^{\text{main}} = W_{\text{main}} \cdot \text{Patchify}(Z^{\text{main}})
\]

\[
h^{\text{obj}} = W_{\text{obj}} \cdot [\text{Patchify}(Z^{\text{obj}}) \,\|\, v \,\|\, c]
\]

\[
h^{\text{arm}} = W_{\text{arm}} \cdot \text{Patchify}(Z^{\text{arm}})
\]

\[
h^{\text{act}} = W_{\text{act}} \cdot Z^{\text{act}}
\]

\[
h^{\text{text}} = W_{\text{text}} \cdot E_{\text{text}}
\]

where:

- \(v\): repeated object visibility
- \(c\): repeated object confidence
- \(\|\): feature concatenation

Implementation:

- object:
  - [`wan_va/modules/model.py:690`](../../wan_va/modules/model.py)
- arm:
  - [`wan_va/modules/model.py:706`](../../wan_va/modules/model.py)
- text:
  - [`wan_va/modules/model.py:719`](../../wan_va/modules/model.py)

### 6.2 Sequence order

Training concatenates tokens in this exact order:

\[
[\tilde{Z}^{\text{main}},\; Z^{\text{main}},\; Z^{\text{obj}},\; Z^{\text{arm}},\; \tilde{Z}^{\text{act}},\; Z^{\text{act}}]
\]

If `arm_dict` is absent, the `Z^{arm}` block is omitted.

Code:

- [`wan_va/modules/model.py:867`](../../wan_va/modules/model.py)

This means:

- main video uses spatial concat across cameras
- object and arm do **not** get spatially concatenated into the main canvas
- object and arm are appended as separate token blocks in sequence space

## 7. Positional IDs and Causal Layout

The model builds token grid IDs for:

- main latent
- object
- arm
- action

Code:

- object grid:
  - [`wan_va/modules/model.py:738`](../../wan_va/modules/model.py)
- arm grid:
  - [`wan_va/modules/model.py:755`](../../wan_va/modules/model.py)

The sequence metadata then assigns frame IDs:

\[
f^{\text{main}} = 2 \cdot \left\lfloor \frac{t}{\text{chunk\_size}} \right\rfloor
\]

\[
f^{\text{obj}} = 2 \cdot \left\lfloor \frac{t}{\text{chunk\_size}} \right\rfloor
\]

\[
f^{\text{arm}} = 2 \cdot \left\lfloor \frac{t}{\text{chunk\_size}} \right\rfloor
\]

\[
f^{\text{act}} = 2 \cdot \left\lfloor \frac{t}{\text{chunk\_size}} \right\rfloor + 1
\]

Code:

- [`wan_va/modules/model.py:790`](../../wan_va/modules/model.py)

Interpretation:

- main/object/arm all live on the "visual" half-step
- action lives on the interleaved half-step after visual context

## 8. Self-Attention vs Cross-Attention

Each transformer block has:

- `attn1`: self-attention over the full multimodal sequence
- `attn2`: cross-attention to text only

Code:

- [`wan_va/modules/model.py:480`](../../wan_va/modules/model.py)

This is important:

- `object` does **not** enter through cross-attention
- `arm` does **not** enter through cross-attention
- both enter through the same self-attended sequence as clean condition streams

So the architecture is:

\[
\text{SelfAttn}(\tilde{Z}^{main}, Z^{main}, Z^{obj}, Z^{arm}, \tilde{Z}^{act}, Z^{act})
\]

followed by

\[
\text{CrossAttn}(\cdot,\; E_{\text{text}})
\]

## 9. Causal Mask

The flex-attention mask is defined in:

- [`wan_va/modules/model.py:150`](../../wan_va/modules/model.py)

The mask has three allowed cases:

1. clean \(\rightarrow\) clean:

\[
n_q = 1,\; n_k = 1,\; f_k \le f_q
\]

2. noisy \(\rightarrow\) clean:

\[
n_q = 0,\; n_k = 1,\; f_k < f_q
\]

3. noisy \(\rightarrow\) noisy:

\[
n_q = 0,\; n_k = 0,\; f_k = f_q
\]

plus:

- same sequence only
- within a temporal window

Formally:

\[
M(q,k)=
\mathbf{1}[\text{same\_seq}(q,k)]
\cdot
\mathbf{1}[|f_q-f_k|\le W]
\cdot
\Big(
\mathbf{1}[n_q=1,n_k=1,f_k\le f_q]
\;\vee\;
\mathbf{1}[n_q=0,n_k=1,f_k<f_q]
\;\vee\;
\mathbf{1}[n_q=0,n_k=0,f_k=f_q]
\Big)
\]

where:

- \(n=1\): clean token
- \(n=0\): noisy token
- \(W\): attention window

This applies uniformly to object and arm as clean visual condition streams, because they are assigned:

- clean noise IDs
- visual frame IDs

So arm does **not** bypass the causal rules.

## 10. How Inference Uses the Conditions

Inference is handled by:

- [`wan_va/wan_va_server.py`](../../wan_va/wan_va_server.py)

### 10.1 Main video encoding

At inference, the server reads live observation frames and encodes:

- `cam_high`
- `cam_wrist`

then width-concatenates them exactly like training:

\[
Z^{\text{main}} = \text{Concat}_{W}(Z^{\text{high}}, Z^{\text{wrist}})
\]

Code:

- [`wan_va/wan_va_server.py:551`](../../wan_va/wan_va_server.py)

### 10.2 Object encoding

If `object_rgb_high` exists in the observation dict:

- it is VAE-encoded
- raw-frame visibility/confidence are aligned to latent-frame count

Code:

- [`wan_va/wan_va_server.py:503`](../../wan_va/wan_va_server.py)

### 10.3 Arm encoding

If `arm_rgb_high` exists:

- it is VAE-encoded
- no extra scalar metadata is attached

Code:

- [`wan_va/wan_va_server.py:535`](../../wan_va/wan_va_server.py)

### 10.4 Packing into inference input dict

Inference constructs:

- `latent_res_lst`
- `object_res_lst`
- `arm_res_lst`
- `action_res_lst`

Code:

- [`wan_va/wan_va_server.py:383`](../../wan_va/wan_va_server.py)

The object entry includes:

\[
\{\text{latents},\text{noisy\_latents},\text{visibility},\text{confidence},\text{frame\_ids}\}
\]

The arm entry includes:

\[
\{\text{latents},\text{noisy\_latents},\text{frame\_ids}\}
\]

### 10.5 KV-cache update order

During closed-loop rollout, `_compute_kv_cache()` writes streams in this order:

1. main latent
2. object
3. arm
4. action/state

Code:

- [`wan_va/wan_va_server.py:800`](../../wan_va/wan_va_server.py)

This ordering mirrors the training-time sequence semantics.

## 11. Important Gap Between Train and Infer

Training and inference share the same stream semantics, but they are still not identical.

Training:

- uses teacher-forced clean conditions
- gets pre-extracted latents from disk
- builds the full multimodal sequence in one forward pass

Inference:

- encodes observation frames online with the VAE
- incrementally fills KV cache
- then generates chunk by chunk

So the major mismatch is **teacher-forcing vs rollout**, not:

- single-view vs dual-view
- object-only vs object+arm sequence semantics

## 12. Short Summary

The current implementation does the following:

1. Main view:
   - `cam_high` and `cam_wrist` are encoded separately and width-concatenated.
2. Object condition:
   - separate masked RGB stream
   - separate latent stream
   - carries `visibility` and `confidence`
3. Arm condition:
   - separate masked RGB stream
   - separate latent stream
   - carries no extra scalar metadata
4. Sequence layout:
   - `noisy main -> clean main -> clean object -> clean arm -> noisy action -> clean action`
5. Attention:
   - object and arm go through self-attention as clean condition streams
   - text goes through cross-attention only
6. Causality:
   - object and arm obey the same causal clean-condition policy
   - they do not get privileged access to future frames

So the arm-conditioned model is not "object replaced by arm".  
It is:

\[
\text{main visual stream}
\;+\;
\text{object clean condition stream}
\;+\;
\text{arm clean condition stream}
\;+\;
\text{text cross-attention}
\;+\;
\text{action stream}
\]

implemented consistently in both training and inference.
