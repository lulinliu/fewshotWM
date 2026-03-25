# Dual-Target Proposal Design

## Goal

Design a proposal pipeline that is semantically correct for robot manipulation tasks while remaining robust for SAM3 text-prompt segmentation.

The core idea is to stop forcing one short phrase to serve two different jobs:

- semantic description of the true manipulated target
- segmentation-friendly text prompt for SAM3

Instead, the VLM should output both.

## Problem With The Current Single-Field Design

A single `target_object` field creates a conflict:

- If the phrase is semantically precise, SAM3 may fail.
  - Examples: `duvet corner`, `drawer handle`
- If the phrase is visually broad, SAM3 may succeed but the semantic label becomes wrong.
  - Examples: `drawer` instead of `drawer handle`
  - `plastic box` instead of `marker`

This is why the pipeline should separate:

- `manipulated_target`: the semantically correct target
- `sam_target`: the segmentation-oriented prompt

## Proposed Output Schema

The VLM proposal stage should return valid JSON with these fields:

```json
{
  "manipulated_target": "drawer handle",
  "sam_target": "drawer",
  "target_type": "part",
  "reason": "The instruction is to open the drawer, so the manipulated part is the handle; a broader drawer prompt is more segmentation-friendly."
}
```

Field definitions:

- `manipulated_target`
  - The semantically correct manipulated object or operated part.
  - Used for reporting, evaluation, reasoning, and downstream semantics.
- `sam_target`
  - The segmentation-friendly prompt to send to SAM3.
  - May be equal to `manipulated_target`, or may be a broader parent region.
- `target_type`
  - One of: `object`, `part`, `deformable`, `container`, `surface`
  - Used to choose fallback rules.
- `reason`
  - Short explanation for debugging.

## Prompt Design

### Input To The VLM

The VLM should receive:

- instruction text from DROID metadata
- synchronized exterior 1 and exterior 2 proposal image sheet

### Required Behavior

The prompt should instruct the VLM to:

- identify the actual manipulated target from the instruction and video jointly
- distinguish between the semantic target and the SAM-friendly target
- prefer the true manipulated object or part for `manipulated_target`
- use a broader but still relevant phrase for `sam_target` only when needed
- avoid visually salient distractors

### Recommended Prompt Template

```text
You are given synchronized frames from two exterior views of the same robot manipulation episode.

Task instruction:
{instruction}

Your job is to identify:
1. the true manipulated target in the task
2. the best short text prompt for SAM3 video segmentation

Definitions:
- manipulated_target: the object or operated part that is truly being manipulated in the task
- sam_target: a short phrase that is most likely to produce a stable SAM3 mask for the manipulated target region

Rules:
- Use both the instruction and the videos.
- manipulated_target should be semantically correct even if it is a part, deformable region, or operated component.
- sam_target may be broader than manipulated_target if that improves segmentation.
- Do not output unrelated but visually salient objects.
- Do not output robot, gripper, table, or background.
- Keep each target phrase short, ideally 1 to 4 words.
- target_type must be one of: object, part, deformable, container, surface.

Return valid JSON only:
{"manipulated_target":"...","sam_target":"...","target_type":"...","reason":"..."}
```

## Target-Type Policy

Use the following policy when generating `sam_target`.

### object

Use the same phrase for both fields unless the object name is overly abstract.

Examples:

- `marker -> marker`
- `green block -> green block`
- `white plate -> white plate`

### part

Use a precise semantic label for `manipulated_target`, but allow `sam_target` to expand to a visually larger parent region.

Examples:

- `drawer handle -> drawer`
- `lid handle -> lid`
- `button -> control panel`

### deformable

Use a precise part or region name semantically, but allow the SAM prompt to expand to a broader cloth or blanket region.

Examples:

- `duvet corner -> duvet`
- `blanket edge -> blanket`
- `cloth corner -> cloth`

### container

If the manipulated item is a container itself, both fields may match. If the target is an object going into a container, prefer the manipulated object.

Examples:

- `bowl -> bowl`
- `marker -> marker`

### surface

Use this only when the task genuinely acts on a surface region.

Examples:

- `table surface -> table`
- `window sill -> windowsill`

## Segmentation Strategy

For each episode, after choosing the compare-derived target view:

1. Run SAM3 with `manipulated_target`
2. Run SAM3 with `sam_target` if different
3. Run arm prompts and union them into `arm_mask`
4. Clean each target candidate with arm subtraction
5. Choose the best mask using a preference rule

### Candidate Prompts

Always build a candidate list in this order:

1. `manipulated_target`
2. `sam_target` if different
3. optional type-specific fallback phrase

Recommended optional fallback phrases:

- for `part`
  - parent region if not already used
- for `deformable`
  - broader cloth term such as `duvet`, `blanket`, or `cloth`
- for `surface`
  - broader surface term

## Mask Selection Rule

Select the final mask with a semantics-first fallback policy.

### Priority

1. If `manipulated_target` yields a usable cleaned mask, use it.
2. Otherwise, if `sam_target` yields a usable cleaned mask, use it.
3. Otherwise, use the best fallback candidate if available.
4. If all fail, mark the episode as unresolved.

### Usable Mask Heuristic

A cleaned candidate is usable if all are true:

- `target_clean_detection_rate >= 0.15`
- `target_clean_mean_area_frac > 0`
- mask does not overlap excessively with arm mask

### Preference Metadata

Store:

- `mask_source = exact`
  - final mask came from `manipulated_target`
- `mask_source = sam_target`
  - final mask came from the segmentation-oriented prompt
- `mask_source = fallback`
  - final mask came from a type-specific backup prompt
- `mask_source = failed`
  - no usable mask found

## Arm Handling

Keep the current arm-cleaning logic, because it already supports a future arm-mask use case.

Recommended arm prompts:

- `robot arm and gripper`
- `robot arm`
- `robot gripper`

Keep saving:

- `target_raw`
- `arm`
- `target_clean`

For the new multi-candidate setup, store masks per candidate prompt.

Suggested directory layout:

```text
masks/<episode>/<view>/candidates/manipulated_target/
masks/<episode>/<view>/candidates/sam_target/
masks/<episode>/<view>/candidates/fallback_0/
masks/<episode>/<view>/arm/
masks/<episode>/<view>/final/
```

## Result Schema

Add these columns to `results.csv`:

- `instruction`
- `manipulated_target`
- `sam_target`
- `target_type`
- `mask_source`
- `final_prompt_used`
- `candidate_prompts`
- `final_detection_rate`
- `final_mean_score`
- `final_mean_area_frac`

Keep the per-candidate metrics in `results.jsonl`.

## Expected Behavior On Known Examples

- `Move the bottom right tip of the duvet to the left`
  - `manipulated_target = duvet corner`
  - `sam_target = duvet`
  - `target_type = deformable`

- `Pick the marker and put it in the plastic box`
  - `manipulated_target = marker`
  - `sam_target = marker`
  - `target_type = object`

- `Take the white plate off of the can and place it on the blue bowl`
  - `manipulated_target = white plate`
  - `sam_target = white plate`
  - `target_type = object`

- `Open the drawer`
  - `manipulated_target = drawer handle`
  - `sam_target = drawer`
  - `target_type = part`

## Evaluation Plan

Compare the next pipeline version against the current instruction-plus-video single-target run.

Primary metrics:

- number of episodes with `final_detection_rate > 0`
- number of episodes with `final_detection_rate >= 0.15`
- number of exact matches where `mask_source = exact`
- number of fallback wins where `mask_source != exact`

Secondary diagnostics:

- count by `target_type`
- failure count by `target_type`
- overlap ratio with arm mask
- manual review sheet for hard cases

## Recommended Implementation Steps

1. Update the VLM proposal prompt and parser to emit the 4-field JSON schema.
2. Extend the per-episode result object with `manipulated_target`, `sam_target`, and `target_type`.
3. Run SAM3 on multiple candidate prompts in priority order.
4. Reuse existing arm segmentation and cleaning logic for every candidate.
5. Add the mask selection rule and store `mask_source`.
6. Save final and candidate masks separately.
7. Re-run the first 20 episodes and compare against the current baseline.

## Minimal First Version

If implementation time needs to stay low, the first practical version should do only this:

- output `manipulated_target`, `sam_target`, `target_type`
- run SAM3 on exactly two prompts:
  - `manipulated_target`
  - `sam_target` if different
- use `manipulated_target` if it works, else fall back to `sam_target`

This will already solve the main conflict without making the pipeline overly complex.
