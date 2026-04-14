#!/usr/bin/env python3
"""
Generate a PDF diagram of the LingBot-VA (fewshotWM) inference pipeline.
Shows inputs, outputs, and the full data flow.
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np


def draw_box(ax, x, y, w, h, text, color='#E3F2FD', edge_color='#1565C0',
             fontsize=9, text_color='black', alpha=1.0, style='round,pad=0.1',
             fontweight='normal', linestyle='-'):
    """Draw a rounded rectangle with centered text."""
    box = FancyBboxPatch((x - w/2, y - h/2), w, h,
                          boxstyle=style,
                          facecolor=color, edgecolor=edge_color,
                          linewidth=1.5, alpha=alpha, linestyle=linestyle)
    ax.add_patch(box)
    ax.text(x, y, text, ha='center', va='center', fontsize=fontsize,
            color=text_color, fontweight=fontweight, wrap=True,
            linespacing=1.3)


def draw_arrow(ax, x1, y1, x2, y2, color='#455A64', style='->', lw=1.5):
    """Draw an arrow between two points."""
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, color=color, lw=lw,
                               connectionstyle='arc3,rad=0'))


def draw_curved_arrow(ax, x1, y1, x2, y2, color='#455A64', rad=0.3):
    """Draw a curved arrow."""
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color, lw=1.5,
                               connectionstyle=f'arc3,rad={rad}'))


def create_diagram():
    fig, ax = plt.subplots(1, 1, figsize=(18, 26))
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 26)
    ax.axis('off')

    # ============================================================
    # Title
    # ============================================================
    ax.text(9, 25.3, 'LingBot-VA Inference Pipeline',
            ha='center', va='center', fontsize=20, fontweight='bold',
            color='#1A237E')
    ax.text(9, 24.8, 'Causal World Modeling + Action Inference (AR-Diffusion)',
            ha='center', va='center', fontsize=12, color='#546E7A')

    # ============================================================
    # INPUT SECTION
    # ============================================================
    # Input background
    input_bg = FancyBboxPatch((0.5, 21.8), 17, 2.6,
                               boxstyle='round,pad=0.15',
                               facecolor='#FFF8E1', edgecolor='#F57F17',
                               linewidth=2, alpha=0.5)
    ax.add_patch(input_bg)
    ax.text(1.3, 24.1, 'INPUTS', fontsize=13, fontweight='bold', color='#E65100')

    # Input boxes
    draw_box(ax, 3.5, 23.1, 4.5, 1.2,
             'Camera Images (RGB)\n'
             'observation.images.top [H,W,3]\n'
             'observation.images.wrist [H,W,3]\n'
             '(256×256 resolution)',
             color='#FFECB3', edge_color='#FF8F00', fontsize=8.5)

    draw_box(ax, 9, 23.1, 4, 1.2,
             'Task Prompt (Text)\n'
             '"Pick up the red cube\n'
             'and place it on the table"',
             color='#FFECB3', edge_color='#FF8F00', fontsize=8.5)

    draw_box(ax, 14.2, 23.1, 4, 1.2,
             'Previous Action State\n'
             'state: np.array [C, F, H]\n'
             '(Robot proprioception)',
             color='#FFECB3', edge_color='#FF8F00', fontsize=8.5)

    # ============================================================
    # PHASE 1: RESET & ENCODING
    # ============================================================
    phase1_bg = FancyBboxPatch((0.5, 18.0), 17, 3.4,
                                boxstyle='round,pad=0.15',
                                facecolor='#E8F5E9', edgecolor='#2E7D32',
                                linewidth=2, alpha=0.4)
    ax.add_patch(phase1_bg)
    ax.text(1.3, 21.1, 'PHASE 1: Reset & Encoding', fontsize=12,
            fontweight='bold', color='#1B5E20')

    # VAE Encoder
    draw_box(ax, 4.5, 20.2, 5.5, 0.9,
             'Wan2.2 VAE Encoder\n'
             'RGB [B,3,F,H,W] → Latent [B,48,F,16,32]',
             color='#C8E6C9', edge_color='#388E3C', fontsize=8.5)

    # T5 Text Encoder
    draw_box(ax, 13, 20.2, 5, 0.9,
             'T5 Text Encoder\n'
             'Text → Embeddings [B, L, 4096]',
             color='#C8E6C9', edge_color='#388E3C', fontsize=8.5)

    # Latent Normalization
    draw_box(ax, 4.5, 19.0, 5.5, 0.7,
             'Latent Normalization\n'
             '(μ - mean) / std  (per-channel stats)',
             color='#C8E6C9', edge_color='#388E3C', fontsize=8.5)

    # Action Normalization
    draw_box(ax, 13, 19.0, 5, 0.7,
             'Action Quantile Normalization\n'
             'state → [-1, 1] via (q01, q99)',
             color='#C8E6C9', edge_color='#388E3C', fontsize=8.5)

    # KV Cache
    draw_box(ax, 9, 18.2, 6, 0.6,
             'Compute & Cache KV (Context for future predictions)',
             color='#A5D6A7', edge_color='#2E7D32', fontsize=8.5, fontweight='bold')

    # Arrows: Input → Phase 1
    draw_arrow(ax, 3.5, 22.5, 4.5, 20.7)
    draw_arrow(ax, 9, 22.5, 13, 20.7)
    draw_arrow(ax, 14.2, 22.5, 13, 19.4)
    draw_arrow(ax, 4.5, 19.75, 4.5, 19.35)
    draw_arrow(ax, 4.5, 18.65, 7.5, 18.5, color='#2E7D32')
    draw_arrow(ax, 13, 18.65, 10.5, 18.5, color='#2E7D32')

    # ============================================================
    # PHASE 2: PREPARE INPUTS
    # ============================================================
    phase2_bg = FancyBboxPatch((0.5, 15.3), 17, 2.3,
                                boxstyle='round,pad=0.15',
                                facecolor='#E3F2FD', edgecolor='#1565C0',
                                linewidth=2, alpha=0.4)
    ax.add_patch(phase2_bg)
    ax.text(1.3, 17.3, 'PHASE 2: Prepare Denoising Inputs', fontsize=12,
            fontweight='bold', color='#0D47A1')

    draw_box(ax, 4.5, 16.6, 5, 0.8,
             'Patch Embedding\n'
             'Unfold patches (1,2,2) → MLP → [B, seq, 3072]',
             color='#BBDEFB', edge_color='#1565C0', fontsize=8.5)

    draw_box(ax, 13, 16.6, 5, 0.8,
             'Grid ID Generation\n'
             '[frame_id, h_id, w_id, type]\n'
             'type: 0=latent, 1=action',
             color='#BBDEFB', edge_color='#1565C0', fontsize=8.5)

    draw_box(ax, 4.5, 15.7, 5, 0.5,
             'Random Noise: Video [B,48,4,H,W]',
             color='#90CAF9', edge_color='#1565C0', fontsize=8.5)

    draw_box(ax, 13, 15.7, 5, 0.5,
             'Random Noise: Action [B,30,4,8,1]',
             color='#90CAF9', edge_color='#1565C0', fontsize=8.5)

    # Arrows
    draw_arrow(ax, 6, 17.95, 4.5, 17.0)
    draw_arrow(ax, 12, 17.95, 13, 17.0)

    # ============================================================
    # PHASE 3: VIDEO DENOISING
    # ============================================================
    phase3_bg = FancyBboxPatch((0.5, 12.0), 8, 2.9,
                                boxstyle='round,pad=0.15',
                                facecolor='#F3E5F5', edgecolor='#7B1FA2',
                                linewidth=2, alpha=0.4)
    ax.add_patch(phase3_bg)
    ax.text(1.3, 14.6, 'PHASE 3: Video Denoising', fontsize=11,
            fontweight='bold', color='#4A148C')
    ax.text(1.3, 14.25, '(5 Flow Match steps)', fontsize=9, color='#6A1B9A')

    draw_box(ax, 4.5, 13.6, 7, 0.8,
             'WanTransformer3D (30 layers)\n'
             'Self-Attn → Cross-Attn(text) → FFN + RoPE 3D',
             color='#E1BEE7', edge_color='#7B1FA2', fontsize=8.5)

    draw_box(ax, 4.5, 12.7, 7, 0.7,
             'Classifier-Free Guidance (scale=5.0)\n'
             'pred = pred_pos + s*(pred_pos - pred_neg)',
             color='#CE93D8', edge_color='#7B1FA2', fontsize=8.5)

    draw_box(ax, 4.5, 12.2, 4, 0.35,
             'Flow Match Scheduler Step',
             color='#CE93D8', edge_color='#7B1FA2', fontsize=8)

    # Loop arrow for denoising
    draw_curved_arrow(ax, 7.5, 12.2, 7.8, 13.6, color='#7B1FA2', rad=-0.5)
    ax.text(8.15, 12.9, '×5', fontsize=10, fontweight='bold', color='#7B1FA2')

    # Arrows
    draw_arrow(ax, 4.5, 15.45, 4.5, 14.05)

    # ============================================================
    # PHASE 4: ACTION DENOISING
    # ============================================================
    phase4_bg = FancyBboxPatch((9.5, 12.0), 8, 2.9,
                                boxstyle='round,pad=0.15',
                                facecolor='#FFF3E0', edgecolor='#E65100',
                                linewidth=2, alpha=0.4)
    ax.add_patch(phase4_bg)
    ax.text(10.2, 14.6, 'PHASE 4: Action Denoising', fontsize=11,
            fontweight='bold', color='#BF360C')
    ax.text(10.2, 14.25, '(10 Flow Match steps)', fontsize=9, color='#D84315')

    draw_box(ax, 13.5, 13.6, 7, 0.8,
             'WanTransformer3D (30 layers)\n'
             'Self-Attn → Cross-Attn(text) → FFN + RoPE 3D',
             color='#FFE0B2', edge_color='#E65100', fontsize=8.5)

    draw_box(ax, 13.5, 12.7, 7, 0.7,
             'Action Masking + Guidance (scale=1.0)\n'
             'Zero out unused action channels',
             color='#FFCC80', edge_color='#E65100', fontsize=8.5)

    draw_box(ax, 13.5, 12.2, 4, 0.35,
             'Action Scheduler Step (snr_shift=1.0)',
             color='#FFCC80', edge_color='#E65100', fontsize=8)

    # Loop arrow
    draw_curved_arrow(ax, 16.5, 12.2, 16.8, 13.6, color='#E65100', rad=-0.5)
    ax.text(17.05, 12.9, '×10', fontsize=10, fontweight='bold', color='#E65100')

    # Arrows
    draw_arrow(ax, 13, 15.45, 13.5, 14.05)

    # Connection: video KV → action denoising
    draw_curved_arrow(ax, 8, 12.7, 10, 13.2, color='#455A64', rad=0.2)
    ax.text(8.5, 13.15, 'cached\nKV', fontsize=7, color='#455A64', ha='center')

    # ============================================================
    # PHASE 5: POST-PROCESSING
    # ============================================================
    phase5_bg = FancyBboxPatch((0.5, 9.0), 17, 2.6,
                                boxstyle='round,pad=0.15',
                                facecolor='#ECEFF1', edgecolor='#37474F',
                                linewidth=2, alpha=0.4)
    ax.add_patch(phase5_bg)
    ax.text(1.3, 11.3, 'PHASE 5: Post-Processing', fontsize=12,
            fontweight='bold', color='#263238')

    draw_box(ax, 4.5, 10.5, 5, 0.7,
             'Denoised Video Latents\n'
             '[B, 48, 4, H, W]',
             color='#CFD8DC', edge_color='#455A64', fontsize=8.5)

    draw_box(ax, 13, 10.5, 5.5, 0.7,
             'Inverse Quantile Normalization\n'
             '(a+1)/2 * (q99-q01) + q01',
             color='#CFD8DC', edge_color='#455A64', fontsize=8.5)

    draw_box(ax, 4.5, 9.6, 5, 0.7,
             'VAE Decoder (Optional)\n'
             'Latent → Predicted Video [B,3,F,H,W]',
             color='#B0BEC5', edge_color='#455A64', fontsize=8.5,
             linestyle='--')

    draw_box(ax, 13, 9.6, 5.5, 0.7,
             'Select Valid Action Channels\n'
             'action[used_action_channel_ids]',
             color='#CFD8DC', edge_color='#455A64', fontsize=8.5)

    # Arrows
    draw_arrow(ax, 4.5, 12.0, 4.5, 10.85)
    draw_arrow(ax, 13.5, 12.0, 13, 10.85)
    draw_arrow(ax, 4.5, 10.15, 4.5, 9.95)
    draw_arrow(ax, 13, 10.15, 13, 9.95)

    # ============================================================
    # OUTPUT SECTION
    # ============================================================
    output_bg = FancyBboxPatch((0.5, 6.5), 17, 2.6,
                                boxstyle='round,pad=0.15',
                                facecolor='#E8EAF6', edgecolor='#283593',
                                linewidth=2, alpha=0.5)
    ax.add_patch(output_bg)
    ax.text(1.3, 8.8, 'OUTPUTS', fontsize=13, fontweight='bold', color='#1A237E')

    draw_box(ax, 4.5, 7.8, 5.5, 1.0,
             'Predicted Future Video\n'
             '(World Model Output)\n'
             'Reconstructed RGB frames\n'
             '[B, 3, F, H, W]',
             color='#C5CAE9', edge_color='#283593', fontsize=8.5)

    draw_box(ax, 13, 7.8, 6, 1.0,
             'Action Sequence\n'
             '[C_used, F=4] per chunk\n'
             'EEF pos(7) + joints(7) + gripper(1)\n'
             '× 2 arms = 30 dims total',
             color='#C5CAE9', edge_color='#283593', fontsize=8.5)

    draw_box(ax, 13, 6.9, 6, 0.5,
             '→ Sent to Robot Controller for Execution',
             color='#9FA8DA', edge_color='#283593', fontsize=9,
             fontweight='bold')

    # Arrows
    draw_arrow(ax, 4.5, 9.25, 4.5, 8.35)
    draw_arrow(ax, 13, 9.25, 13, 8.35)

    # ============================================================
    # STREAMING / KV CACHE NOTE
    # ============================================================
    note_bg = FancyBboxPatch((0.5, 4.0), 17, 2.1,
                              boxstyle='round,pad=0.15',
                              facecolor='#FFFDE7', edgecolor='#F9A825',
                              linewidth=2, alpha=0.5)
    ax.add_patch(note_bg)
    ax.text(1.3, 5.85, 'Streaming Inference (KV Caching)', fontsize=12,
            fontweight='bold', color='#F57F17')

    ax.text(1.5, 5.3,
            '• Frame chunk size = 4 frames per inference call\n'
            '• Attention window = 30 chunks (lookback)\n'
            '• KV cache updated on last denoising step (update_cache=1)\n'
            '• Enables long-horizon predictions without recomputing all history',
            fontsize=9, color='#5D4037', va='top', linespacing=1.5)

    # ============================================================
    # KEY PARAMETERS TABLE
    # ============================================================
    table_bg = FancyBboxPatch((0.5, 0.3), 17, 3.3,
                               boxstyle='round,pad=0.15',
                               facecolor='#F1F8E9', edgecolor='#558B2F',
                               linewidth=2, alpha=0.5)
    ax.add_patch(table_bg)
    ax.text(1.3, 3.4, 'Key Inference Parameters', fontsize=12,
            fontweight='bold', color='#33691E')

    params = [
        ('Parameter', 'Value', 'Description'),
        ('frame_chunk_size', '4', 'Frames processed per call'),
        ('attn_window', '30', 'KV cache lookback (chunks)'),
        ('num_inference_steps', '5', 'Video denoising steps'),
        ('action_num_inference_steps', '10', 'Action denoising steps'),
        ('guidance_scale (video)', '5.0', 'CFG for video generation'),
        ('guidance_scale (action)', '1.0', 'CFG for action prediction'),
        ('snr_shift (video / action)', '5.0 / 1.0', 'Flow Match noise schedule'),
        ('action_dim', '30', 'Total action dimensions'),
        ('latent_channels', '48', 'VAE latent channels'),
        ('transformer_layers', '30', 'Transformer depth'),
    ]

    y_start = 3.05
    for i, (p, v, d) in enumerate(params):
        y_pos = y_start - i * 0.25
        fw = 'bold' if i == 0 else 'normal'
        ax.text(1.5, y_pos, p, fontsize=8, fontweight=fw, color='#33691E',
                family='monospace')
        ax.text(7.5, y_pos, v, fontsize=8, fontweight=fw, color='#33691E',
                family='monospace')
        ax.text(10.5, y_pos, d, fontsize=8, fontweight=fw, color='#33691E')

    # Horizontal line under header
    ax.plot([1.3, 16.5], [y_start - 0.12, y_start - 0.12],
            color='#558B2F', lw=0.8, alpha=0.5)

    plt.tight_layout()
    return fig


if __name__ == '__main__':
    fig = create_diagram()
    output_path = '/scratch/project/prj-02-phai-lab/lulin/fewshotWM/inference_pipeline.pdf'
    fig.savefig(output_path, format='pdf', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'PDF saved to: {output_path}')
