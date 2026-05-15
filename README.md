# Text-Guided Brain Tumor Segmentation


This project implements a multimodal deep learning framework that integrates FLAIR MRI images and radiology text reports for brain tumor segmentation. The model produces a tumor segmentation mask and a generated text embedding that is compared against the ground-truth report, demonstrating cross-modal correlation.

## Features

- **Text-Guided U-Net Architecture:** A multimodal segmentation model featuring an Encoder-Decoder structure with Cross-Attention Fusion at the bottleneck.
- **Cross-Modal Correlation:** Generates a text embedding from image features to compare with ground-truth radiology reports (via cosine similarity).
- **Gradio Web UI:** An interactive web interface for running inferences, visualizing segmentation results (MRI, Probability map, Mask, and Overlay), and analyzing text alignment statistics.

## Project Structure

- `app.py`: Gradio web application for model inference and visualization.
- `model.py`: PyTorch implementation of the `TextGuidedUNet`, including `ConvBlock`, `CrossAttentionFusion`, and `TextGenerationHead`.
- `notebook.ipynb`: Jupyter notebook for model training, ablation studies, explainability metrics, and comprehensive performance evaluation.
- `requirements.txt`: Python dependencies required to run the project.

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/gnanadeep256/multimodal-brain-tumor-segmentation
   cd multimodal-brain-tumor-segmentation
   ```

2. Create a virtual environment and activate it:
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. Ensure you have the trained model weights (`best_model.pth`) and the dataset (`FLAIR_BRATS2020_split` and `TextBRats` directories) in the project folder.
2. Run the Gradio app:
   ```bash
   python app.py
   ```
3. Open the provided local URL (usually `http://127.0.0.1:7860`) in your web browser.
4. Upload an MRI volume (`.npy`) and its corresponding Text embedding (`.npy`).
5. Adjust the slice index and segmentation threshold, then click **Run segmentation**.

## Model Architecture Details

The `TextGuidedUNet` takes as input:
- `img`: `(B, 1, 128, 128)` FLAIR MRI slice
- `text_emb`: `(B, 768)` mean-pooled text embedding

It outputs:
- `seg_out`: `(B, 1, 128, 128)` segmentation logits
- `gen_text`: `(B, 768)` generated text embedding (trained to match GT text)

The architecture contains:
- **Encoder:** 3 ConvBlocks (64→128→256 channels)
- **Bottleneck & Fusion:** ConvBlock (512 channels) + CrossAttentionFusion (8 heads)
- **Decoder:** 3 ConvBlocks (256→128→64 channels) with skip connections
- **Output Heads:** 1x1 Conv for segmentation logits and a Dense block for text generation.
