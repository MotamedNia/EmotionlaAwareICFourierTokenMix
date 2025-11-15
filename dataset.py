"""
Dataset handling for Styled-GIT emotion captioning.
Supports efficient image loading, tokenization, and batching.
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms
from torchvision.transforms.functional import InterpolationMode
import os
from typing import List, Tuple, Optional, Dict, Any


# CLIP normalization constants
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


# ============================================================================
# Dataset Classes
# ============================================================================

class StyledGitDataset(Dataset):
    """
    PyTorch Dataset for emotion-conditioned image captioning.
    
    Features:
    • Efficient image loading and CLIP-standard preprocessing
    • Pre-tokenized captions for faster training
    • Support for arbitrary emotion categories
    • Memory-efficient with optional pre-caching
    
    Args:
        image_paths (List[str]): List of image file paths
        captions (List[str]): List of caption texts
        style_labels (List[int]): List of emotion/style category IDs
        tokenizer: Hugging Face tokenizer instance
        max_length (int): Maximum caption length in tokens. Default: 50
        image_size (int): Target image size. Default: 224
        pre_cache (bool): Pre-cache all tokens. Default: True
    """
    
    def __init__(
        self,
        image_paths: List[str],
        captions: List[str],
        style_labels: List[int],
        tokenizer,
        max_length: int = 50,
        image_size: int = 224,
        pre_cache: bool = True,
    ):
        assert len(image_paths) == len(captions) == len(style_labels), \
            "Image paths, captions, and style labels must have same length"
        
        self.image_paths = image_paths
        self.captions = captions
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.image_size = image_size
        
        # Convert style labels to tensor
        self.style_ids = torch.as_tensor(style_labels, dtype=torch.long)
        
        # Pre-tokenize all captions (on CPU, once)
        if pre_cache:
            toks = tokenizer(
                captions,
                truncation=True,
                padding="max_length",
                max_length=max_length,
                return_tensors="pt"
            )
            self.input_ids = toks.input_ids          # [N, L]
            self.attn_mask = toks.attention_mask     # [N, L]
        else:
            self.input_ids = None
            self.attn_mask = None
        
        # Image preprocessing pipeline (CLIP-compatible)
        self.transform = transforms.Compose([
            transforms.Resize(image_size, interpolation=InterpolationMode.BICUBIC),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
        ])
    
    def __len__(self) -> int:
        """Return dataset length."""
        return len(self.captions)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Get a sample from the dataset.
        
        Args:
            idx (int): Sample index
        
        Returns:
            Tuple containing:
            - pixel_values (torch.Tensor): Image tensor (3, H, W)
            - style_id (torch.Tensor): Emotion ID (scalar)
            - input_ids (torch.Tensor): Caption token IDs (L,)
            - attention_mask (torch.Tensor): Attention mask (L,)
        """
        # Load and transform image
        img_path = self.image_paths[idx]
        
        # Verify image exists
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Image not found: {img_path}")
        
        try:
            img = Image.open(img_path).convert("RGB")
            pixel_values = self.transform(img)  # [3, H, W] float32
        except Exception as e:
            raise RuntimeError(f"Error loading image {img_path}: {str(e)}")
        
        # Get style ID
        style_id = self.style_ids[idx]
        
        # Get tokenized caption
        if self.input_ids is not None:
            # Pre-cached
            input_ids = self.input_ids[idx]
            attn_mask = self.attn_mask[idx]
        else:
            # Tokenize on-the-fly
            toks = self.tokenizer(
                self.captions[idx],
                truncation=True,
                padding="max_length",
                max_length=self.max_length,
                return_tensors="pt"
            )
            input_ids = toks.input_ids.squeeze(0)
            attn_mask = toks.attention_mask.squeeze(0)
        
        return pixel_values, style_id, input_ids, attn_mask


# ============================================================================
# Batch Collation
# ============================================================================

class CaptionCollator:
    """
    Custom collation function for caption batches.
    Handles variable-length sequences properly.
    """
    
    def __call__(self, batch: List[Tuple]) -> Dict[str, torch.Tensor]:
        """
        Collate batch samples.
        
        Args:
            batch (List[Tuple]): List of samples from dataset
        
        Returns:
            Dict[str, torch.Tensor]: Batched tensors
        """
        pixel_values, style_ids, input_ids, attn_masks = zip(*batch)
        
        return {
            "pixel_values": torch.stack(pixel_values),
            "style_ids": torch.stack(style_ids),
            "input_ids": torch.stack(input_ids),
            "attention_mask": torch.stack(attn_masks),
        }


# ============================================================================
# DataLoader Factory
# ============================================================================

def create_dataloader(
    image_paths: List[str],
    captions: List[str],
    style_labels: List[int],
    tokenizer,
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 4,
    max_length: int = 50,
    image_size: int = 224,
    drop_last: bool = False,
    pre_cache: bool = True,
) -> DataLoader:
    """
    Create a DataLoader for caption training/evaluation.
    
    Args:
        image_paths (List[str]): Image file paths
        captions (List[str]): Caption texts
        style_labels (List[int]): Emotion category IDs
        tokenizer: Hugging Face tokenizer
        batch_size (int): Batch size. Default: 32
        shuffle (bool): Shuffle data. Default: True
        num_workers (int): Number of worker threads. Default: 4
        max_length (int): Max caption length. Default: 50
        image_size (int): Image size. Default: 224
        drop_last (bool): Drop incomplete batches. Default: False
        pre_cache (bool): Pre-cache tokens. Default: True
    
    Returns:
        DataLoader: Configured dataloader
    """
    dataset = StyledGitDataset(
        image_paths=image_paths,
        captions=captions,
        style_labels=style_labels,
        tokenizer=tokenizer,
        max_length=max_length,
        image_size=image_size,
        pre_cache=pre_cache,
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=drop_last,
        collate_fn=CaptionCollator(),
        pin_memory=True,
    )
    
    return dataloader


# ============================================================================
# Data Utilities
# ============================================================================

def load_csv_data(
    csv_path: str,
    image_col: str = "image_file",
    caption_col: str = "utterance",
    emotion_col: str = "emotion_label",
    language_col: Optional[str] = "language",
    language_filter: Optional[str] = "english",
    max_samples: Optional[int] = None,
) -> Tuple[List[str], List[str], List[int]]:
    """
    Load image paths, captions, and emotion labels from CSV.
    
    Args:
        csv_path (str): Path to CSV file
        image_col (str): Image path column name. Default: "image_file"
        caption_col (str): Caption column name. Default: "utterance"
        emotion_col (str): Emotion label column name. Default: "emotion_label"
        language_col (str): Language column name. Default: "language"
        language_filter (str): Filter by language. Default: "english"
        max_samples (int): Max samples to load. Default: None (all)
    
    Returns:
        Tuple containing:
        - image_paths (List[str]): Valid image paths
        - captions (List[str]): Caption texts
        - emotions (List[int]): Emotion IDs
    """
    try:
        import pandas as pd
    except ImportError:
        raise ImportError("pandas is required for CSV loading. Install with: pip install pandas")
    
    df = pd.read_csv(csv_path)
    
    # Filter by language if specified
    if language_filter and language_col in df.columns:
        df = df[df[language_col] == language_filter]
    
    # Filter by max samples
    if max_samples is not None:
        df = df.head(max_samples)
    
    image_paths = []
    captions = []
    emotions = []
    
    for idx, row in df.iterrows():
        # Check if image exists
        img_path = row[image_col]
        if not os.path.exists(img_path):
            print(f"Warning: Image not found, skipping: {img_path}")
            continue
        
        # Get caption
        caption = str(row[caption_col]).strip()
        if not caption:
            print(f"Warning: Empty caption at row {idx}, skipping")
            continue
        
        # Get emotion
        emotion = row[emotion_col]
        
        # Handle string emotion labels
        if isinstance(emotion, str):
            emotion = emotion.lower().strip()
            # You may need to create a mapping dict
        else:
            emotion = int(emotion)
        
        image_paths.append(img_path)
        captions.append(caption)
        emotions.append(emotion)
    
    print(f"Loaded {len(image_paths)} samples from {csv_path}")
    return image_paths, captions, emotions


def create_emotion_mapping(emotions: List) -> Dict:
    """
    Create mapping from emotion strings/values to integer IDs.
    
    Args:
        emotions (List): List of emotion values
    
    Returns:
        Dict: Mapping from emotion to ID
    """
    unique_emotions = list(set(emotions))
    emotion_map = {emotion: idx for idx, emotion in enumerate(sorted(unique_emotions))}
    return emotion_map


def apply_emotion_mapping(emotions: List, emotion_map: Dict) -> List[int]:
    """
    Apply emotion mapping to convert emotions to IDs.
    
    Args:
        emotions (List): List of emotion values
        emotion_map (Dict): Emotion to ID mapping
    
    Returns:
        List[int]: Emotion IDs
    """
    return [emotion_map[emotion] for emotion in emotions]


if __name__ == "__main__":
    # Quick test
    from transformers import GPT2Tokenizer
    
    # Create dummy data
    image_paths = ["dummy1.jpg", "dummy2.jpg", "dummy3.jpg"]
    captions = ["A happy dog", "A sad cat", "A playful bird"]
    style_labels = [0, 1, 2]
    
    # Initialize tokenizer
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    
    # Create dataset (without actual images for this test)
    try:
        dataset = StyledGitDataset(
            image_paths=image_paths,
            captions=captions,
            style_labels=style_labels,
            tokenizer=tokenizer,
        )
        print(f"Dataset created with {len(dataset)} samples")
    except FileNotFoundError as e:
        print(f"Expected error (dummy images don't exist): {e}")
    
    # Test collator
    collator = CaptionCollator()
    print("Collator created successfully")
    print(f"Transforms configured for image size: 224x224")

