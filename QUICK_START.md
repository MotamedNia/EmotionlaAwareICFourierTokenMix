# Quick Start Guide

Get up and running with Styled-GIT in 5 minutes!

## 🚀 Installation

```bash
# Clone or download the repository
cd styled-git-emotion-captioning

# Install dependencies
pip install -r requirements.txt

# Optional: install with package
pip install -e .
```

## 📊 Prepare Your Data

Create a CSV file with your dataset:

```csv
image_file,caption,emotion_label,language
/path/to/image1.jpg,"A beautiful sunset over mountains",happy,english
/path/to/image2.jpg,"Dark clouds gathering",sad,english
/path/to/image3.jpg,"Energetic brushstrokes",energetic,english
```

**Required columns:**
- `image_file`: Path to image
- `caption` or `utterance`: Description text  
- `emotion_label`: Emotion ID (0-8 for 9 emotions)
- `language`: Language code

Place files in a `dataset/` folder.

## 🔧 Training

### Simple Training

```bash
python train.py \
    --train_csv dataset/train.csv \
    --val_csv dataset/val.csv \
    --num_epochs 50 \
    --batch_size 64 \
    --output_dir ./checkpoints
```

### With Custom Parameters

```bash
python train.py \
    --train_csv dataset/train.csv \
    --val_csv dataset/val.csv \
    --num_styles 9 \
    --gamma_value 0.5 \
    --learning_rate 1e-4 \
    --num_epochs 100 \
    --batch_size 32 \
    --output_dir ./my_model
```

## 🖼️ Inference

### Single Image

```python
from inference import CaptionGenerator

# Load model
generator = CaptionGenerator('checkpoints/checkpoint_best_epoch049.pt')

# Generate caption
caption = generator.generate(
    image_path='image.jpg',
    emotion_id=3,  # Happy
    num_beams=5
)
print(f"Caption: {caption}")
```

### Batch Processing

```python
from inference import BatchCaptionProcessor

# Initialize
processor = BatchCaptionProcessor('checkpoints/checkpoint_best_epoch049.pt', batch_size=32)

# Process directory
results = processor.process_directory(
    image_dir='./test_images',
    emotion_id=5,  # Powerful
    output_csv='results.csv'
)

# Results saved to results.csv
```

## 📈 Evaluation

```python
from evaluate import CaptionEvaluator

# Initialize evaluator
evaluator = CaptionEvaluator('checkpoints/checkpoint_best_epoch049.pt')

# Evaluate
results = evaluator.evaluate(
    val_csv='dataset/val.csv',
    compute_bleu=True,
    compute_similarity=True
)

print(f"BLEU Score: {results['bleu_score']:.4f}")
print(f"Semantic Similarity: {results['semantic_similarity']:.4f}")
```

## 🎨 Emotion Categories

For 9 emotions (default):
```
0: awe
1: contemplative
2: despondent
3: energetic
4: gloomy
5: happy
6: poetic
7: powerful
8: scary
```

Generate with different emotions:

```python
for emotion_id in range(9):
    caption = generator.generate('image.jpg', emotion_id)
    print(f"Emotion {emotion_id}: {caption}")
```

## 📁 Output Structure

After training:

```
checkpoints/
├── checkpoint_epoch005.pt      # Checkpoint at epoch 5
├── checkpoint_best_epoch049.pt # Best model
├── checkpoint_final_epoch049.pt # Final model
├── training_history.csv         # Loss curves
└── config.json                  # Training config
```

## 🐛 Troubleshooting

### Out of Memory
```python
# Reduce batch size
python train.py --batch_size 32

# Or use smaller images
python train.py --image_size 224
```

### Slow Training
```bash
# Increase workers
python train.py --num_workers 8

# Use GPU
# (Automatic if CUDA available)
```

### Missing Images
- Verify image paths in CSV are absolute paths or relative to script
- Check file extensions (.jpg, .png, etc.)
- Ensure images are valid RGB images

## 📚 Examples

See `example_usage.py` for comprehensive examples:

```bash
python example_usage.py
```

## 🔗 Next Steps

1. **Check full documentation**: See `README.md` for detailed information
2. **Explore notebooks**: See `notebooks/` folder (if available)
3. **Fine-tune parameters**: Adjust learning rate, batch size, etc.
4. **Add your own emotions**: Modify emotion categories as needed
5. **Deploy model**: Use inference scripts for production

## 💡 Tips

- Start with small batch size (16-32) to test setup
- Use mixed precision for faster training: `--mixed_precision`
- Save config for reproducibility: `--save_config`
- Monitor training with TensorBoard (support coming soon)
- Pre-cache dataset for faster loading

## 📞 Support

For issues or questions:
1. Check error messages carefully
2. Verify data format matches expected CSV
3. Ensure all images exist and are accessible
4. Check GPU/CUDA availability: `python -c "import torch; print(torch.cuda.is_available())"`

---

**Happy training! 🎉**

