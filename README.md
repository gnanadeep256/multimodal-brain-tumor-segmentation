# Text-Guided Brain Tumor Segmentation


This project implements a multimodal deep learning framework that integrates FLAIR MRI images and radiology text reports for brain tumor segmentation. The model utilizes a custom Text-Guided U-Net to produce a tumor segmentation mask along with a generated text embedding that is compared against the ground-truth clinical report. This demonstrates strong cross-modal correlation and improves tumor localization and semantic understanding.

## Datasets
- **FLAIR BRATS2020 Dataset:** [Download on Kaggle](https://www.kaggle.com/datasets/hussainnasirkhan/flair-brats2020)
- **TextBRats Dataset:** Included in this repository.

## Architecture Highlights

The core of the system is the **Text-Guided U-Net** (`model.py`), a multimodal architecture designed to fuse visual and textual modalities:

- **Encoder:** Three Convolutional blocks (64 → 128 → 256 channels) that extract spatial features from the 2D FLAIR MRI slices.
- **Bottleneck & Cross-Attention Fusion:** 
  - A Convolutional block expands the feature map to 512 channels.
  - A **Cross-Attention Fusion module** (8 heads) injects the text embeddings into the visual features. The text embedding acts as the *Query*, while the image features act as *Key* and *Value*.
- **Decoder:** Three Convolutional blocks (256 → 128 → 64 channels) with skip connections that upsample the multimodal features back to the original image resolution.
- **Dual Output Heads:**
  - **Segmentation Head:** A 1x1 Convolution mapping the decoder output to pixel-wise segmentation logits.
  - **Text Generation Head:** Maps the fused bottleneck features back to the 768-dimensional text embedding space (using Global Average Pooling and dense layers). It is trained using cosine similarity to match the ground-truth clinical report, enforcing a strong cross-modal correlation.

## Project Structure

- `app.py`: Gradio web application providing an interactive UI for running inferences. It displays segmentation overlays, probability maps, and text alignment metrics.
- `model.py`: Complete PyTorch implementation of the `TextGuidedUNet` architecture, including the cross-attention blocks and output heads.
- `notebook.ipynb`: Comprehensive Jupyter notebook documenting:
  - Training performance, curves, and evaluation metrics (Dice Coefficient, IoU, Precision, Recall, HD95).
  - Ablation studies and failure case analysis.
  - Explainability via Grad-CAM attention maps and t-SNE embeddings.
- `TextBRats/`: Directory containing the text embeddings for the dataset.

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/gnanadeep256/multimodal-brain-tumor-segmentation
   cd multimodal-brain-tumor-segmentation
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS/Linux:
   source venv/bin/activate
   ```

3. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. Download the [FLAIR BRATS2020 Dataset](https://www.kaggle.com/datasets/hussainnasirkhan/flair-brats2020) from Kaggle and extract it into your project folder.
2. Launch the Gradio inference app:
   ```bash
   python app.py
   ```
3. Open the provided local URL (usually `http://127.0.0.1:7860`) in your browser.
4. Upload an MRI volume (`.npy`) and its corresponding Text embedding (`.npy`) from the `TextBRats` dataset.
5. Adjust the slice index and threshold, then click **Run segmentation** to view the results.
