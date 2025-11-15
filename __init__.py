"""
Styled-GIT: Emotion-Conditioned Image Captioning
================================================

A deep learning model for generating emotion-conditioned image captions using:
- CLIP vision encoder for robust image understanding
- GPT-2 decoder with cross-attention for caption generation  
- Fourier token mixer for enhanced feature fusion
- Style/emotion embeddings for conditioned caption generation

Quick Start:
-----------

Training:
    from train import Trainer
    from models import create_model
    trainer = Trainer(model, tokenizer, device, config)
    trainer.train(train_loader, val_loader)

Inference:
    from inference import CaptionGenerator
    generator = CaptionGenerator('model.pt')
    caption = generator.generate('image.jpg', emotion_id=3)

Evaluation:
    from evaluate import CaptionEvaluator
    evaluator = CaptionEvaluator('model.pt')
    results = evaluator.evaluate('val.csv')

Components:
-----------
- models.py: Model architecture (FourierTokenMix, StyledGitWaveletModel)
- dataset.py: Dataset and dataloader utilities
- train.py: Training script with full training loop
- inference.py: Caption generation and batch processing
- evaluate.py: Evaluation metrics (BLEU, semantic similarity)

For more information:
- README.md: Full documentation
- QUICK_START.md: 5-minute quick start guide
- example_usage.py: Usage examples for all components
"""

__version__ = "1.0.0"
__author__ = "Styled-GIT Contributors"
__license__ = "MIT"

# Import main components for easy access
try:
    from .models import StyledGitWaveletModel, FourierTokenMix, create_model
    from .dataset import StyledGitDataset, create_dataloader, load_csv_data
    from .train import Trainer, Config
    from .inference import CaptionGenerator, BatchCaptionProcessor
    from .evaluate import CaptionEvaluator, SemanticSimilarityEvaluator
except ImportError as e:
    print(f"Warning: Could not import some components: {e}")

__all__ = [
    "StyledGitWaveletModel",
    "FourierTokenMix",
    "create_model",
    "StyledGitDataset",
    "create_dataloader",
    "load_csv_data",
    "Trainer",
    "Config",
    "CaptionGenerator",
    "BatchCaptionProcessor",
    "CaptionEvaluator",
    "SemanticSimilarityEvaluator",
]

