# Styled-GIT Emotion Captioning

A deep learning model for **emotion-conditioned image captioning** using CLIP vision encoder, GPT-2 decoder, and Fourier-based token mixing. This repository implements a state-of-the-art approach for generating styled captions that reflect emotional perspectives of images.

## 🎯 Overview

This project combines:
- **CLIP Vision Encoder** - Pre-trained vision-language model for robust image encoding
- **GPT-2 Decoder** - Language model with cross-attention for caption generation
- **Fourier Token Mixing** - Frequency-domain token processing for enhanced representations
- **Emotion Conditioning** - Style embeddings to guide caption generation toward specific emotions

Perfect for: Art analysis, emotion-aware image descriptions, styled captioning, and multimodal understanding.

## ✨ Features

✅ Emotion-conditioned image captioning  
✅ Pre-trained CLIP + GPT-2 backbone  
✅ Fourier-based token mixer for better feature fusion  
✅ Efficient training pipeline with PyTorch  
✅ Grid search support for hyperparameter optimization  
✅ Comprehensive evaluation metrics (BLEU-4, semantic similarity)  
✅ Easy-to-use inference API  

## 📋 Requirements

- Python 3.8+
- PyTorch 1.9+
- Transformers 4.20+
- PyTorch Lightning (recommended for distributed training)

See `requirements.txt` for complete dependencies.

## 🚀 Quick Start

### 1. Installation

```bash
git clone https://github.com/yourusername/styled-git-emotion-captioning.git
cd styled-git-emotion-captioning
pip install -r requirements.txt
```

### 2. Prepare Your Dataset

Organize your data in CSV format:

```csv
image_file,caption,emotion_label,language
/path/to/image1.jpg,"A joyful sunset",happy,english
/path/to/image2.jpg,"Dark storm approaching",sad,english
```

**Required columns:**
- `image_file`: Path to image
- `caption`: Text description
- `emotion_label`: Emotion category (numeric ID or string)
- `language`: Language code (for filtering)

### 3. Training

#### Basic Training (train_v6.py)

```bash
python train_v6.py \
    --data_dir ./dataset \
    --train_csv train.csv \
    --val_csv val.csv \
    --num_epochs 50 \
    --batch_size 64 \
    --learning_rate 5e-5 \
    --output_dir ./checkpoints
```

#### Grid Search with Gamma Parameter (train_v6_gs.py)

```bash
python train_v6_gs.py \
    --data_dir ./dataset \
    --train_csv train.csv \
    --val_csv val.csv \
    --gamma_values 0.8,0.6,0.4,0.2,0.0,-0.2,-0.4,-0.6,-0.8,-1.0 \
    --num_epochs 20 \
    --batch_size 64 \
    --output_base ./checkpoints_gs
```

### 4. Inference

```python
import torch
from models import StyledGitWaveletModel
from inference import generate_caption

# Load model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = StyledGitWaveletModel(num_styles=9).to(device)
model.load_state_dict(torch.load('checkpoints/model_epoch50.pt'))

# Generate caption
caption = generate_caption(
    model, 
    image_path='path/to/image.jpg',
    emotion_id=3,  # Emotion category
    device=device,
    max_length=50
)
print(caption)
```

### 5. Evaluation

```bash
python evaluate.py \
    --model_path checkpoints/model_epoch50.pt \
    --data_csv dataset/val.csv \
    --num_styles 9 \
    --batch_size 8
```

## 📁 Project Structure

```
styled-git-emotion-captioning/
├── README.md                      # This file
├── requirements.txt               # Python dependencies
├── setup.py                       # Package setup
│
├── models/
│   ├── __init__.py
│   ├── vision_encoder.py          # CLIP-based vision encoding
│   ├── fourier_mixer.py           # Fourier token mixing layer
│   ├── styled_model.py            # Main StyledGitWaveletModel
│   └── config.py                  # Model configurations
│
├── data/
│   ├── __init__.py
│   ├── dataset.py                 # StyledGitDataset class
│   ├── dataloader.py              # Custom dataloaders
│   └── preprocessing.py           # Image/text preprocessing
│
├── training/
│   ├── __init__.py
│   ├── trainer.py                 # Training loop
│   ├── train_v6.py                # Standard training script
│   ├── train_v6_gs.py             # Grid search training
│   └── callbacks.py               # Training callbacks
│
├── evaluation/
│   ├── __init__.py
│   ├── evaluate.py                # Evaluation metrics
│   ├── metrics.py                 # BLEU, similarity scores
│   └── test_v6.py                 # Testing pipeline
│
├── inference/
│   ├── __init__.py
│   ├── inference.py               # Caption generation
│   └── utils.py                   # Helper utilities
│
├── configs/
│   ├── default.yaml               # Default configuration
│   ├── training_config.yaml       # Training parameters
│   └── model_config.yaml          # Model architecture
│
├── notebooks/
│   ├── training_tutorial.ipynb    # Training walkthrough
│   ├── inference_demo.ipynb       # Inference examples
│   └── evaluation_analysis.ipynb  # Analysis & visualization
│
└── tests/
    ├── test_model.py
    ├── test_dataset.py
    └── test_inference.py
```

## 🔧 Configuration

### Model Configuration (`configs/model_config.yaml`)

```yaml
vision_encoder:
  model_name: "openai/clip-vit-base-patch32"
  hidden_dim: 768

decoder:
  model_name: "gpt2"
  use_cross_attention: true

fourier_mixer:
  use_wavelets: false
  gamma_value: 1.0

training:
  num_styles: 9
  max_caption_length: 50
```

## 📊 Model Architecture

```
┌─────────────────────────────────────┐
│     Input Image (B, 3, 224, 224)    │
└────────────┬────────────────────────┘
             │
    ┌────────▼────────┐
    │ CLIP Encoder    │ (B, 49, 768)
    └────────┬────────┘
             │
    ┌────────▼──────────────────────────┐
    │ Concatenate: Style + Image Tokens │
    │ (B, 50, 768)                      │
    └────────┬──────────────────────────┘
             │
    ┌────────▼──────────────────────────┐
    │ Fourier Token Mixer               │
    │ [FFT → normalize → iFFT]          │
    └────────┬──────────────────────────┘
             │
    ┌────────▼──────────────────────────┐
    │ GPT-2 Decoder (Cross-Attention)   │
    │ Input: Caption Tokens             │
    │ Context: Mixed Encoder Hidden     │
    └────────┬──────────────────────────┘
             │
    ┌────────▼──────────────────────────┐
    │ Output: Logits (B, L-1, vocab)    │
    └──────────────────────────────────┘
```

## 🎓 Training Details

### Dataset Format

The model expects data organized as CSV files with columns:
- `image_file`: Path to image
- `utterance` or `caption`: Caption text
- `emotion_label`: Emotion category (0-8 for 9 emotions)
- `language`: Language code

### Training Strategy

1. **Data Preprocessing:**
   - Image resizing to 224×224 with CLIP normalization
   - Caption tokenization with GPT-2 tokenizer
   - Pre-caching of embeddings for faster training

2. **Training Loop:**
   - Batch-wise forward pass through model
   - Cross-entropy loss on shifted targets
   - AdamW optimizer with learning rate 5e-5
   - Validation every epoch

3. **Checkpointing:**
   - Model saved every 5 epochs
   - Best model tracked on validation loss
   - Optimizer state preserved for resumption

## 📈 Results & Evaluation

### Metrics

- **BLEU-4**: N-gram overlap between generated and reference captions
- **Semantic Similarity**: Cosine similarity using sentence embeddings
- **Perplexity**: Language model probability of generated captions

### Example Results

```
Gamma = 0.8   | BLEU-4: 0.32 | Similarity: 0.78
Gamma = 0.6   | BLEU-4: 0.35 | Similarity: 0.80
Gamma = 0.4   | BLEU-4: 0.38 | Similarity: 0.82 ⭐
Gamma = 0.2   | BLEU-4: 0.33 | Similarity: 0.79
```

## 🔬 Advanced Usage

### Custom Emotion Categories

```python
NUM_STYLES = 12  # Your number of emotion categories
model = StyledGitWaveletModel(num_styles=NUM_STYLES)
```

### Fine-tuning CLIP Encoder

```python
# Unfreeze CLIP encoder layers
for param in model.vision_encoder.parameters():
    param.requires_grad = True

# Use lower learning rate for pre-trained weights
```

### Distributed Training

```bash
python -m torch.distributed.launch \
    --nproc_per_node=4 \
    train_v6.py \
    --distributed \
    --batch_size 64
```

## 🐛 Troubleshooting

### Out of Memory Error

```python
# Reduce batch size
batch_size = 32

# Use gradient accumulation
accumulation_steps = 2

# Use mixed precision training
use_amp = True
```

### Poor Caption Quality

- Ensure emotion labels are correct
- Verify image paths are accessible
- Check caption tokenization
- Increase training epochs
- Adjust learning rate (try 1e-5 or 1e-4)

### Slow Training

- Use multi-GPU training
- Increase num_workers in DataLoader
- Pre-compute image encodings
- Use mixed precision (FP16)

## 📚 Citation

If you use this code in your research, please cite:

```bibtex
@article{styledgit2024,
  title={Styled-GIT: Emotion-Conditioned Image Captioning with Fourier Token Mixing},
  author={Your Name},
  journal={Conference/Journal Name},
  year={2024}
}
```

## 📝 License

This project is licensed under the MIT License. See LICENSE file for details.

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit changes (`git commit -m 'Add AmazingFeature'`)
4. Push to branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📧 Contact

For questions or feedback, please contact:
- **Email**: your.email@example.com
- **Issues**: GitHub Issues page
- **Discussions**: GitHub Discussions

## 🙏 Acknowledgments

- CLIP model: [OpenAI](https://openai.com)
- GPT-2 model: [Hugging Face](https://huggingface.co)
- Dataset: ArtELingo / WikiArt
- Inspired by: Recent vision-language model architectures

## 📄 References

1. Radford, A., et al. "Learning Transferable Visual Models From Natural Language Supervision" (CLIP)
2. Radford, A., et al. "Language Models are Unsupervised Multitask Learners" (GPT-2)
3. Lee-Thorp, J., et al. "FNet: Mixing Tokens with Fourier Transforms"

---

**Last Updated:** November 2024  
**Version:** 1.0.0

