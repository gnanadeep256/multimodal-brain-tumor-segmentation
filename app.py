# app.py — Text-Guided Brain Tumor Segmentation
# Run: python app.py

import gradio as gr
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import io

from model import TextGuidedUNet

# ── Config ────────────────────────────────────────────────
MODEL_PATH = "best_model.pth"
DEVICE     = "cuda" if torch.cuda.is_available() \
             else "cpu"
IMG_SIZE   = 128
TEXT_DIM   = 768

# ── Load model ────────────────────────────────────────────
print(f"Loading model on {DEVICE} …")
model = TextGuidedUNet(in_ch=1, text_dim=TEXT_DIM)
model.load_state_dict(
    torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()
print("Model ready ")


# ── Helpers ───────────────────────────────────────────────
def preprocess_image(npy_path, slice_idx):
    vol    = np.load(npy_path).astype(np.float32)
    sl     = int(np.clip(slice_idx, 0,
                         vol.shape[2] - 1))
    img_sl = vol[:, :, sl]
    mn, mx = img_sl.min(), img_sl.max()
    if mx - mn > 1e-6:
        img_sl = (img_sl - mn) / (mx - mn)
    return np.clip(img_sl, 0, 1), sl


def load_text_embedding(npy_path):
    emb = np.load(npy_path).astype(np.float32)
    if emb.ndim == 3:
        emb = emb.squeeze(0)    # (128, 768)
    return emb.mean(axis=0)     # (768,)


def run_inference(img_sl, text_emb_np, threshold):
    img_t  = torch.from_numpy(img_sl)\
                 .unsqueeze(0).unsqueeze(0)\
                 .to(DEVICE)
    text_t = torch.from_numpy(text_emb_np)\
                  .unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        seg_logits, gen_text_emb = model(
            img_t, text_t)
        prob_map   = torch.sigmoid(seg_logits)\
                         .cpu().numpy()[0, 0]
        pred_mask  = (prob_map > threshold)\
                         .astype(np.float32)
        gen_text_np = gen_text_emb.cpu()\
                          .numpy()[0]
    return prob_map, pred_mask, gen_text_np


def compute_text_similarity(gen_emb, gt_emb):
    """Cosine similarity between generated
       and ground-truth text embeddings."""
    gn = gen_emb / (np.linalg.norm(gen_emb)
                    + 1e-8)
    tn = gt_emb  / (np.linalg.norm(gt_emb)
                    + 1e-8)
    return float(np.dot(gn, tn))


def make_result_figure(img_sl, pred_mask,
                        prob_map):
    fig, axes = plt.subplots(1, 4,
                              figsize=(16, 4))
    fig.patch.set_facecolor("white")

    axes[0].imshow(img_sl, cmap="gray",
                   vmin=0, vmax=1)
    axes[0].set_title("Input MRI slice",
                      fontweight="bold")
    axes[0].axis("off")

    im = axes[1].imshow(prob_map, cmap="jet",
                        vmin=0, vmax=1)
    axes[1].set_title("Tumour probability",
                      fontweight="bold")
    axes[1].axis("off")
    plt.colorbar(im, ax=axes[1],
                 fraction=0.046, pad=0.04)

    axes[2].imshow(pred_mask, cmap="hot",
                   vmin=0, vmax=1)
    axes[2].set_title("Predicted mask",
                      fontweight="bold")
    axes[2].axis("off")

    overlay = np.stack([img_sl] * 3, axis=-1)
    overlay = np.clip(overlay, 0, 1)
    overlay[pred_mask > 0.5] = [0.9, 0.2, 0.2]
    axes[3].imshow(overlay)
    axes[3].set_title(
        "Segmentation overlay\n(red = tumour)",
        fontweight="bold")
    axes[3].axis("off")

    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=120,
                bbox_inches="tight")
    buf.seek(0)
    pil_img = Image.open(buf).copy()
    plt.close(fig)
    return pil_img


def make_text_figure(gen_emb, gt_emb,
                     similarity):
    """Bar chart comparing generated vs GT
       text embedding dimensions (first 40)."""
    fig, axes = plt.subplots(2, 1,
                              figsize=(12, 5))
    fig.patch.set_facecolor("white")
    dims = np.arange(40)

    axes[0].bar(dims, gt_emb[:40],
                color="#4C72B0", alpha=0.7,
                label="GT text embedding")
    axes[0].bar(dims, gen_emb[:40],
                color="#DD8452", alpha=0.7,
                label="Generated text embedding")
    axes[0].set_title(
        f"Text Embedding Alignment "
        f"(first 40 dims) — "
        f"Cosine Similarity: {similarity:.4f}",
        fontweight="bold")
    axes[0].legend(fontsize=9)
    axes[0].set_xlabel("Embedding dimension")
    axes[0].set_ylabel("Value")
    axes[0].grid(alpha=0.3)

    diff = np.abs(gen_emb[:40] - gt_emb[:40])
    axes[1].bar(dims, diff,
                color="#E74C3C", alpha=0.8)
    axes[1].set_title(
        "Absolute difference per dimension",
        fontweight="bold")
    axes[1].set_xlabel("Embedding dimension")
    axes[1].set_ylabel("|gen - gt|")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=120,
                bbox_inches="tight")
    buf.seek(0)
    pil_img = Image.open(buf).copy()
    plt.close(fig)
    return pil_img


# ── Main prediction function ──────────────────────────────
def predict(img_file, text_file,
            slice_idx, threshold):
    try:
        img_sl, used_sl = preprocess_image(
            img_file.name, int(slice_idx))
        gt_text_emb     = load_text_embedding(
            text_file.name)

        prob_map, pred_mask, gen_text_emb = \
            run_inference(
                img_sl, gt_text_emb,
                float(threshold))

        # ── Text correlation ──────────────────────
        similarity = compute_text_similarity(
            gen_text_emb, gt_text_emb)

        # ── Stats ─────────────────────────────────
        tumour_px  = int(pred_mask.sum())
        tumour_pct = tumour_px / \
                     (IMG_SIZE * IMG_SIZE) * 100
        max_prob   = float(prob_map.max())
        mean_prob  = float(
            prob_map[pred_mask > 0.5].mean()) \
            if tumour_px > 0 else 0.0

        # Cross-modal correlation score
        dice_approx = (2 * tumour_px) / \
                      (tumour_px +
                       (pred_mask > 0).sum()
                       + 1e-6)
        cross_modal = (float(max_prob)
                       + similarity) / 2.0

        stats = (
            f"── Segmentation ──────────────────\n"
            f"Slice used         : {used_sl}/127\n"
            f"Tumour pixels      : {tumour_px}"
            f"/{IMG_SIZE*IMG_SIZE}"
            f" ({tumour_pct:.2f}%)\n"
            f"Max probability    : {max_prob:.4f}\n"
            f"Mean prob (tumour) : {mean_prob:.4f}\n"
            f"Threshold used     : {threshold}\n"
            f"\n── Text Correlation ───────────────\n"
            f"Text cosine sim    : "
            f"{similarity:.4f}\n"
            f"  (1.0 = perfect match with GT text)\n"
            f"Cross-modal score  : "
            f"{cross_modal:.4f}\n"
            f"\n── System ─────────────────────────\n"
            f"Device             : {DEVICE}\n"
            f"Model params       : ~11M"
        )

        seg_fig  = make_result_figure(
            img_sl, pred_mask, prob_map)
        text_fig = make_text_figure(
            gen_text_emb, gt_text_emb,
            similarity)

        return seg_fig, text_fig, stats

    except Exception as e:
        err = (f"Error: {str(e)}\n\n"
               f"Check that you uploaded valid "
               f".npy files.")
        return None, None, err


# ── Gradio UI ─────────────────────────────────────────────
with gr.Blocks(
        title="Brain Tumor Segmentation",
        theme=gr.themes.Soft()) as demo:

    gr.Markdown("""
    # Text-Guided Brain Tumor Segmentation
    **Team 11 — Deep Learning Course Project**
    T. Gnanadeep (CS23B1016) | P. Karthik (CS23B1045)

    > Upload a FLAIR MRI volume and its radiology
    > report embedding. The model produces a
    > **tumour segmentation** AND a
    > **generated text embedding** that is compared
    > against the ground-truth report — demonstrating
    > cross-modal correlation.
    """)

    with gr.Row():
        # ── LEFT: Inputs ──────────────────────────
        with gr.Column(scale=1):
            gr.Markdown("### Inputs")
            img_file = gr.File(
                label="MRI volume (.npy)"
                       " — shape: (128,128,128)",
                file_types=[".npy"])
            text_file = gr.File(
                label="Text embedding (.npy)"
                       " — shape: (1,128,768)",
                file_types=[".npy"])
            slice_sl = gr.Slider(
                minimum=0, maximum=127,
                value=64, step=1,
                label="Axial slice index (0–127)")
            thresh_sl = gr.Slider(
                minimum=0.1, maximum=0.9,
                value=0.5, step=0.05,
                label="Segmentation threshold")
            run_btn = gr.Button(
                " Run segmentation",
                variant="primary")

        # ── RIGHT: Outputs ────────────────────────
        with gr.Column(scale=2):
            gr.Markdown("### Results")
            out_seg = gr.Image(
                label="Segmentation result"
                       " (MRI | Probability"
                       " | Mask | Overlay)",
                type="pil")
            out_txt = gr.Image(
                label="Text alignment"
                       " (Generated vs GT"
                       " embedding)",
                type="pil")
            out_stats = gr.Textbox(
                label="Statistics & "
                       "Cross-modal Correlation",
                lines=14,
                interactive=False)

    gr.Markdown("""
    ---
    ### How to use
    1. Upload `image_N.npy` from
       `FLAIR_BRATS2020_split/train/images/`
    2. Upload the matching
       `BraTS20_Training_XXX_flair_text.npy`
       from `TextBraTSData/`
    3. Browse slices with the slice slider
    4. Adjust threshold for sensitivity
    5. Click **Run segmentation**

    ### What the outputs show
    | Panel | Description |
    |---|---|
    | Segmentation result | MRI → probability → mask → overlay |
    | Text alignment | Generated text embedding vs GT embedding |
    | Statistics | Tumour pixels, cosine similarity, cross-modal score |

    ### 📐 Cross-modal correlation
    The model generates a **text embedding from
    the image features** (via the text generation head).
    This is compared against the ground-truth
    radiology report embedding using cosine similarity.
    Score near **1.0** = strong alignment between
    what the model sees and what the radiologist wrote.
    """)

    run_btn.click(
        fn      = predict,
        inputs  = [img_file, text_file,
                   slice_sl, thresh_sl],
        outputs = [out_seg, out_txt, out_stats],
    )

if __name__ == "__main__":
    demo.launch(
        share       = False,
        server_port = 7860,
        show_error  = True,
    )