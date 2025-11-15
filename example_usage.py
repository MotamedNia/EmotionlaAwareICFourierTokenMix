"""
Example usage of Styled-GIT for training, inference, and evaluation.
"""

import torch
from transformers import GPT2Tokenizer

# ============================================================================
# Example 1: Training
# ============================================================================

def example_training():
    """Example: Train a new model."""
    from train import Config, Trainer, set_seed, get_device
    from models import create_model
    from dataset import create_dataloader, load_csv_data
    
    print("="*60)
    print("Example 1: Training")
    print("="*60 + "\n")
    
    # Setup
    set_seed(42)
    device = get_device()
    config = Config()
    config.num_epochs = 3  # Quick training for demo
    config.batch_size = 16
    
    # Load data (create dummy data for demo)
    print("Loading training data...")
    # In real scenario:
    # train_paths, train_captions, train_emotions = load_csv_data("dataset/train.csv")
    # For demo, we'll use synthetic data
    train_paths = ["dummy_image.jpg"] * 100
    train_captions = ["A description"] * 100
    train_emotions = [i % 9 for i in range(100)]
    
    # Initialize tokenizer
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    
    # Create dataloader (note: this will fail without real images)
    # train_loader = create_dataloader(train_paths, train_captions, train_emotions, tokenizer)
    
    # Create model
    print("Creating model...")
    model = create_model(gamma_value=1.0, num_styles=9, device=device)
    
    # Create trainer
    trainer = Trainer(model, tokenizer, device, config)
    
    print(f"Model ready for training on {device}")
    print(f"Config: {config.to_dict()}\n")


# ============================================================================
# Example 2: Single Image Inference
# ============================================================================

def example_single_inference():
    """Example: Generate caption for a single image."""
    from inference import CaptionGenerator
    
    print("="*60)
    print("Example 2: Single Image Inference")
    print("="*60 + "\n")
    
    # This requires a trained model checkpoint
    print("Usage:")
    print("  from inference import CaptionGenerator")
    print("  ")
    print("  # Initialize generator")
    print("  generator = CaptionGenerator('checkpoint/model.pt')")
    print("  ")
    print("  # Generate caption with emotion conditioning")
    print("  caption = generator.generate(")
    print("      image_path='image.jpg',")
    print("      emotion_id=3,  # Happy")
    print("      num_beams=5,")
    print("  )")
    print("  print(f'Generated caption: {caption}')\n")


# ============================================================================
# Example 3: Batch Processing
# ============================================================================

def example_batch_inference():
    """Example: Generate captions for multiple images."""
    from inference import BatchCaptionProcessor
    
    print("="*60)
    print("Example 3: Batch Processing")
    print("="*60 + "\n")
    
    print("Usage:")
    print("  from inference import BatchCaptionProcessor")
    print("  ")
    print("  # Initialize processor")
    print("  processor = BatchCaptionProcessor('checkpoint/model.pt', batch_size=32)")
    print("  ")
    print("  # Process directory of images")
    print("  results = processor.process_directory(")
    print("      image_dir='./images',")
    print("      emotion_id=5,  # Powerful")
    print("      output_csv='captions.csv'")
    print("  )")
    print("  ")
    print("  # Results contain image paths and generated captions\n")


# ============================================================================
# Example 4: Evaluation
# ============================================================================

def example_evaluation():
    """Example: Evaluate model performance."""
    from evaluate import CaptionEvaluator
    
    print("="*60)
    print("Example 4: Evaluation")
    print("="*60 + "\n")
    
    print("Usage:")
    print("  from evaluate import CaptionEvaluator")
    print("  ")
    print("  # Initialize evaluator")
    print("  evaluator = CaptionEvaluator('checkpoint/model.pt')")
    print("  ")
    print("  # Evaluate on validation set")
    print("  results = evaluator.evaluate(")
    print("      val_csv='dataset/val.csv',")
    print("      compute_bleu=True,")
    print("      compute_similarity=True,")
    print("  )")
    print("  ")
    print("  print(f\"BLEU Score: {results['bleu_score']:.4f}\")")
    print("  print(f\"Semantic Similarity: {results['semantic_similarity']:.4f}\")\n")


# ============================================================================
# Example 5: Model Creation and Inspection
# ============================================================================

def example_model_creation():
    """Example: Create and inspect model architecture."""
    from models import create_model, get_model_parameters
    
    print("="*60)
    print("Example 5: Model Creation")
    print("="*60 + "\n")
    
    # Create model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(gamma_value=0.5, num_styles=9, device=device)
    
    # Get parameters
    params = get_model_parameters(model)
    
    print(f"Model created on device: {device}")
    print(f"Total parameters: {params['total']:,}")
    print(f"Trainable parameters: {params['trainable']:,}")
    print(f"\nModel architecture:")
    print(f"  - Vision encoder: CLIP ViT-base-patch32")
    print(f"  - Language decoder: GPT-2")
    print(f"  - Style embedding dim: 768")
    print(f"  - Fourier mixer gamma: 0.5")
    print(f"  - Number of emotions: 9\n")


# ============================================================================
# Example 6: Data Loading
# ============================================================================

def example_data_loading():
    """Example: Load and prepare data."""
    from dataset import load_csv_data, create_emotion_mapping, apply_emotion_mapping
    
    print("="*60)
    print("Example 6: Data Loading")
    print("="*60 + "\n")
    
    print("Usage:")
    print("  from dataset import load_csv_data, create_emotion_mapping")
    print("  ")
    print("  # Load data from CSV")
    print("  image_paths, captions, emotions = load_csv_data(")
    print("      'dataset/train.csv',")
    print("      image_col='image_file',")
    print("      caption_col='utterance',")
    print("      emotion_col='emotion_label',")
    print("      language_filter='english',")
    print("  )")
    print("  ")
    print("  print(f'Loaded {len(image_paths)} samples')")
    print("  ")
    print("  # Handle string emotion labels")
    print("  if isinstance(emotions[0], str):")
    print("      emotion_map = create_emotion_mapping(emotions)")
    print("      emotions = [emotion_map[e] for e in emotions]\n")


# ============================================================================
# Example 7: Advanced - Custom Training Loop
# ============================================================================

def example_custom_training():
    """Example: Custom training loop with advanced features."""
    
    print("="*60)
    print("Example 7: Custom Training Loop")
    print("="*60 + "\n")
    
    print("Usage:")
    print("  import torch")
    print("  from models import create_model")
    print("  from dataset import create_dataloader")
    print("  ")
    print("  # Setup")
    print("  device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')")
    print("  model = create_model(num_styles=9, device=device)")
    print("  optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)")
    print("  ")
    print("  # Training loop")
    print("  for epoch in range(num_epochs):")
    print("      for batch in train_loader:")
    print("          # Forward pass")
    print("          logits = model(")
    print("              pixel_values=batch['pixel_values'],")
    print("              style_ids=batch['style_ids'],")
    print("              input_ids=batch['input_ids'],")
    print("              attention_mask=batch['attention_mask'],")
    print("          )")
    print("          ")
    print("          # Compute loss")
    print("          targets = batch['input_ids'][:, 1:]")
    print("          loss = loss_fn(logits.view(-1, logits.size(-1)), targets.view(-1))")
    print("          ")
    print("          # Backward pass")
    print("          loss.backward()")
    print("          optimizer.step()")
    print("          optimizer.zero_grad()\n")


# ============================================================================
# Example 8: Emotion Categories
# ============================================================================

def example_emotions():
    """Example: Emotion categories and mapping."""
    from inference import get_emotion_names
    
    print("="*60)
    print("Example 8: Emotion Categories")
    print("="*60 + "\n")
    
    emotions = get_emotion_names(num_styles=9)
    
    print("Available emotion categories (num_styles=9):")
    for emotion_id, emotion_name in sorted(emotions.items()):
        print(f"  {emotion_id}: {emotion_name}")
    
    print("\nUsage in caption generation:")
    print("  generator = CaptionGenerator('model.pt')")
    print("  ")
    for emotion_id, emotion_name in sorted(emotions.items())[:3]:
        print(f"  # Generate {emotion_name} caption")
        print(f"  caption = generator.generate('image.jpg', emotion_id={emotion_id})")
        print()


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    print("\n")
    print("╔" + "="*58 + "╗")
    print("║" + " "*58 + "║")
    print("║" + "  Styled-GIT Emotion Captioning - Usage Examples".center(58) + "║")
    print("║" + " "*58 + "║")
    print("╚" + "="*58 + "╝")
    print()
    
    # Run examples
    example_model_creation()
    example_single_inference()
    example_batch_inference()
    example_evaluation()
    example_data_loading()
    example_emotions()
    example_custom_training()
    
    print("\n" + "="*60)
    print("For more information, see README.md")
    print("="*60 + "\n")

