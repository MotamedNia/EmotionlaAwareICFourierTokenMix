# Package Structure

Complete directory organization and file descriptions for Styled-GIT.

## 📁 Directory Layout

```
styled-git-emotion-captioning/
│
├── Core Documentation
│   ├── README.md                    # Main documentation
│   ├── QUICK_START.md              # 5-minute quick start guide
│   ├── PACKAGE_STRUCTURE.md        # This file
│   └── LICENSE                     # MIT License
│
├── Core Code (Main Modules)
│   ├── __init__.py                 # Package initialization
│   ├── models.py                   # Model architecture & components
│   ├── dataset.py                  # Data loading & preprocessing
│   ├── train.py                    # Training script & trainer class
│   ├── inference.py                # Caption generation utilities
│   └── evaluate.py                 # Evaluation metrics & benchmarking
│
├── Configuration & Setup
│   ├── setup.py                    # Package installation setup
│   ├── requirements.txt            # Python dependencies
│   ├── config.yaml                 # Configuration parameters
│   ├── .gitignore                  # Git ignore patterns
│   └── example_usage.py            # Usage examples
│
└── Notebooks (Optional)
    ├── training_tutorial.ipynb     # Training walkthrough
    ├── inference_demo.ipynb        # Inference examples
    └── evaluation_analysis.ipynb   # Analysis & visualization
```

## 📄 File Descriptions

### Documentation Files

#### README.md
- **Purpose**: Complete project documentation
- **Contents**: 
  - Project overview and features
  - Installation instructions
  - Usage examples (training, inference, evaluation)
  - Architecture overview
  - Model details and results
  - Troubleshooting guide
  - Citation information
- **Audience**: All users

#### QUICK_START.md
- **Purpose**: Get started in 5 minutes
- **Contents**:
  - Quick installation
  - Data preparation template
  - Training commands
  - Inference examples
  - Emotion categories
  - Basic troubleshooting
- **Audience**: New users wanting quick results

#### PACKAGE_STRUCTURE.md
- **Purpose**: This document - package organization
- **Contents**:
  - Directory layout
  - File descriptions
  - Module relationships
  - Usage guide
- **Audience**: Developers, package maintainers

#### LICENSE
- **Purpose**: MIT License
- **Usage**: Legal permissions and restrictions

### Core Modules

#### __init__.py
- **Purpose**: Package initialization and imports
- **Exports**: Main classes for easy access
- **Usage**: `from styled_git import CaptionGenerator`

#### models.py
- **Purpose**: Model architecture implementation
- **Classes**:
  - `FourierTokenMix`: Fourier-based token mixer
  - `StyledGitWaveletModel`: Main model class
- **Functions**:
  - `create_model()`: Factory function
  - `get_model_parameters()`: Parameter counting
- **Features**: 
  - CLIP vision encoder
  - GPT-2 language decoder
  - Style embeddings
  - Caption generation

#### dataset.py
- **Purpose**: Data handling and preprocessing
- **Classes**:
  - `StyledGitDataset`: Custom PyTorch dataset
  - `CaptionCollator`: Batch collation
- **Functions**:
  - `create_dataloader()`: Factory for dataloaders
  - `load_csv_data()`: CSV loading with filtering
  - `create_emotion_mapping()`: String-to-ID mapping
- **Features**:
  - CLIP-compatible image preprocessing
  - Efficient tokenization
  - Multi-worker support

#### train.py
- **Purpose**: Training pipeline
- **Classes**:
  - `Config`: Configuration management
  - `Trainer`: Training loop implementation
- **Functions**:
  - `set_seed()`: Reproducibility
  - `get_device()`: Hardware detection
  - `count_parameters()`: Model analysis
- **Features**:
  - Mixed precision training (optional)
  - Gradient clipping
  - Checkpoint saving
  - Loss history tracking

#### inference.py
- **Purpose**: Caption generation
- **Classes**:
  - `CaptionGenerator`: Single/batch inference
  - `BatchCaptionProcessor`: Directory processing
- **Functions**:
  - `load_model_checkpoint()`: Model loading
  - `get_emotion_names()`: Emotion mapping
  - `demo_single_image()`: Demo function
- **Features**:
  - Beam search decoding
  - Sampling options
  - Batch processing
  - CSV output

#### evaluate.py
- **Purpose**: Model evaluation
- **Classes**:
  - `SemanticSimilarityEvaluator`: Semantic metrics
  - `CaptionEvaluator`: Comprehensive evaluation
- **Functions**:
  - `compute_bleu_score()`: BLEU-4 metric
  - `compute_perplexity()`: Language model perplexity
  - `evaluate_multiple_checkpoints()`: Batch evaluation
- **Features**:
  - BLEU-4 scoring
  - Semantic similarity (sentence transformers)
  - Perplexity calculation
  - Result aggregation

### Configuration Files

#### setup.py
- **Purpose**: Package installation
- **Features**:
  - Version management
  - Dependency specification
  - Entry points for CLI
  - Package metadata

#### requirements.txt
- **Purpose**: Python dependencies
- **Contents**:
  - Core: torch, transformers, torchvision
  - Data: pandas, pillow, numpy, scikit-learn
  - Evaluation: nltk, sentence-transformers
  - Optional: pytorch-wavelets (commented)

#### config.yaml
- **Purpose**: Hyperparameter configuration
- **Sections**:
  - Model: Architecture parameters
  - Training: Learning, optimization settings
  - Data: Dataset paths, preprocessing
  - Output: Checkpoint management
  - Inference: Generation parameters
  - Evaluation: Metric computation
  - Hardware: GPU/CPU settings
  - Advanced: Fine-tuning options
  - GridSearch: Hyperparameter tuning

#### .gitignore
- **Purpose**: Git version control
- **Ignores**:
  - Python cache (`__pycache__/`, `.pyc`)
  - Virtual environments
  - Checkpoints and models
  - Data files
  - IDE configurations
  - OS files

#### example_usage.py
- **Purpose**: Usage examples for all components
- **Functions**:
  - `example_training()`: Training setup
  - `example_single_inference()`: Single image inference
  - `example_batch_inference()`: Batch processing
  - `example_evaluation()`: Model evaluation
  - `example_model_creation()`: Model instantiation
  - `example_data_loading()`: Data loading
  - `example_custom_training()`: Advanced training
  - `example_emotions()`: Emotion categories
- **Usage**: `python example_usage.py`

## 🔗 Module Relationships

```
models.py (Architecture)
    └── USES: transformers (CLIP, GPT-2)
       
dataset.py (Data)
    └── USES: models.py (tokenizer)
    └── USES: torchvision (transforms)
    
train.py (Training)
    ├── USES: models.py (create_model)
    ├── USES: dataset.py (create_dataloader)
    └── OUTPUTS: checkpoints/
    
inference.py (Generation)
    ├── USES: models.py (StyledGitWaveletModel)
    ├── USES: dataset.py (for tokenizer)
    └── INPUTS: checkpoints/
    
evaluate.py (Evaluation)
    ├── USES: models.py (model loading)
    ├── USES: dataset.py (create_dataloader)
    ├── USES: inference.py (caption generation)
    └── USES: sentence-transformers, nltk
```

## 💻 Usage Workflows

### Workflow 1: Training a New Model
```
1. Prepare dataset CSV → dataset.py
2. Create dataloaders → dataset.py
3. Initialize model → models.py
4. Run training loop → train.py
5. Save checkpoints → train.py
```

### Workflow 2: Inference with Trained Model
```
1. Load checkpoint → inference.py
2. Load image(s) → dataset.py
3. Generate caption(s) → inference.py
4. Display/save results → output
```

### Workflow 3: Model Evaluation
```
1. Load checkpoint → evaluate.py
2. Load validation set → dataset.py
3. Generate captions → inference.py
4. Compute metrics → evaluate.py
5. Save results → CSV
```

### Workflow 4: Hyperparameter Tuning
```
1. Setup grid search parameters → config.yaml
2. Load data → dataset.py
3. Train multiple models → train.py
4. Evaluate each → evaluate.py
5. Select best → results analysis
```

## 🚀 Getting Started

### Option 1: Quick Start (5 mins)
→ See `QUICK_START.md`

### Option 2: Full Documentation
→ See `README.md`

### Option 3: Learn by Example
→ Run `python example_usage.py`

### Option 4: Installation
```bash
pip install -e .
```

## 📊 Data Formats

### Input: CSV Dataset
```csv
image_file,caption,emotion_label,language
/path/image1.jpg,description,0,english
```

### Output: Generated Captions
```csv
image_path,caption,emotion_id
/path/image1.jpg,"Generated description",3
```

### Output: Evaluation Results
```csv
epoch,train_loss,val_loss
1,2.345,2.123
2,2.234,2.045
```

## 🔍 Key Classes at a Glance

| Class | Module | Purpose |
|-------|--------|---------|
| `StyledGitWaveletModel` | models.py | Main model architecture |
| `FourierTokenMix` | models.py | Token mixing layer |
| `StyledGitDataset` | dataset.py | PyTorch dataset |
| `Trainer` | train.py | Training loop manager |
| `Config` | train.py | Configuration handler |
| `CaptionGenerator` | inference.py | Caption generation |
| `CaptionEvaluator` | evaluate.py | Evaluation pipeline |

## 📝 Typical File Sizes

- **models.py**: ~400 lines
- **dataset.py**: ~350 lines
- **train.py**: ~450 lines
- **inference.py**: ~380 lines
- **evaluate.py**: ~420 lines
- **Total Python**: ~2000 lines of production code

## 🎓 Educational Aspects

- **Vision-Language Models**: CLIP encoder integration
- **Language Models**: GPT-2 with cross-attention
- **Frequency Domain Processing**: Fourier token mixing
- **PyTorch Best Practices**: DataLoader, distributed training
- **ML Engineering**: Training pipelines, evaluation metrics
- **Software Design**: OOP, factory patterns, configuration management

## 🤝 Contributing Guidelines

1. Follow existing code style (PEP 8)
2. Add docstrings to new functions/classes
3. Update README if adding features
4. Add tests if creating new modules
5. Update PACKAGE_STRUCTURE.md for major changes

## 📚 References

- CLIP: [OpenAI Blog](https://openai.com/blog/clip/)
- GPT-2: [Hugging Face Hub](https://huggingface.co/gpt2)
- PyTorch: [Official Documentation](https://pytorch.org/docs/)
- Transformers: [Hugging Face](https://huggingface.co/transformers/)

---

**Last Updated**: November 2024  
**Package Version**: 1.0.0

