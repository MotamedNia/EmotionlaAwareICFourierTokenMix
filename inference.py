"""
Inference utilities for Styled-GIT caption generation.
Supports single image inference and batch processing.
"""

import torch
import torch.nn as nn
from PIL import Image
from transformers import GPT2Tokenizer, CLIPFeatureExtractor
import os
from typing import List, Dict, Optional, Union
from pathlib import Path
import numpy as np

from models import StyledGitWaveletModel


# ============================================================================
# Single Image Inference
# ============================================================================

class CaptionGenerator:
    """Generate captions for images with emotion conditioning."""
    
    def __init__(
        self,
        model_path: str,
        num_styles: int = 9,
        gamma_value: float = 1.0,
        device: Optional[torch.device] = None,
    ):
        """
        Initialize caption generator.
        
        Args:
            model_path (str): Path to model checkpoint
            num_styles (int): Number of emotion categories. Default: 9
            gamma_value (float): Fourier mixer gamma. Default: 1.0
            device (torch.device): Device to use. Default: auto
        """
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.num_styles = num_styles
        self.gamma_value = gamma_value
        
        # Initialize model
        self.model = StyledGitWaveletModel(
            gamma_value=gamma_value,
            num_styles=num_styles,
        )
        
        # Load checkpoint
        if os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location=self.device)
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                self.model.load_state_dict(checkpoint["model_state_dict"])
            else:
                self.model.load_state_dict(checkpoint)
            print(f"Loaded model from {model_path}")
        else:
            raise FileNotFoundError(f"Model checkpoint not found: {model_path}")
        
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # Get processors
        self.feature_extractor = CLIPFeatureExtractor.from_pretrained(
            "openai/clip-vit-base-patch32"
        )
        self.tokenizer = self.model.tokenizer
    
    def generate(
        self,
        image_path: str,
        emotion_id: int,
        max_length: int = 50,
        num_beams: int = 5,
        temperature: float = 1.0,
        do_sample: bool = False,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
    ) -> str:
        """
        Generate caption for a single image.
        
        Args:
            image_path (str): Path to image file
            emotion_id (int): Emotion category ID (0 to num_styles-1)
            max_length (int): Maximum caption length. Default: 50
            num_beams (int): Beam search width. Default: 5
            temperature (float): Sampling temperature. Default: 1.0
            do_sample (bool): Use sampling vs greedy. Default: False
            top_k (int): Top-k sampling. Default: None
            top_p (float): Nucleus sampling. Default: None
        
        Returns:
            str: Generated caption
        """
        # Validate inputs
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        if not 0 <= emotion_id < self.num_styles:
            raise ValueError(f"emotion_id must be 0-{self.num_styles-1}, got {emotion_id}")
        
        # Load and preprocess image
        image = Image.open(image_path).convert("RGB")
        inputs = self.feature_extractor(images=image, return_tensors="pt")
        pixel_values = inputs.pixel_values.to(self.device)  # (1, 3, 224, 224)
        
        # Prepare emotion ID
        style_id = torch.tensor([emotion_id], device=self.device)
        
        # Generate caption
        with torch.no_grad():
            caption = self.model.generate_caption(
                pixel_values=pixel_values,
                style_id=style_id,
                max_length=max_length,
                num_beams=num_beams,
                temperature=temperature,
                do_sample=do_sample,
            )
        
        return caption
    
    def generate_batch(
        self,
        image_paths: List[str],
        emotion_ids: Union[List[int], int],
        **kwargs
    ) -> List[str]:
        """
        Generate captions for multiple images.
        
        Args:
            image_paths (List[str]): List of image file paths
            emotion_ids (Union[List[int], int]): Emotion ID(s). Single ID applies to all.
            **kwargs: Arguments passed to generate()
        
        Returns:
            List[str]: Generated captions
        """
        # Handle single emotion ID for all images
        if isinstance(emotion_ids, int):
            emotion_ids = [emotion_ids] * len(image_paths)
        
        assert len(image_paths) == len(emotion_ids), \
            "image_paths and emotion_ids must have same length"
        
        captions = []
        for img_path, emotion_id in zip(image_paths, emotion_ids):
            caption = self.generate(img_path, emotion_id, **kwargs)
            captions.append(caption)
        
        return captions


# ============================================================================
# Batch Processing
# ============================================================================

class BatchCaptionProcessor:
    """Process images in batches for efficient inference."""
    
    def __init__(
        self,
        model_path: str,
        num_styles: int = 9,
        batch_size: int = 32,
        device: Optional[torch.device] = None,
    ):
        """
        Initialize batch processor.
        
        Args:
            model_path (str): Path to model checkpoint
            num_styles (int): Number of emotion categories
            batch_size (int): Batch size for processing
            device (torch.device): Device to use
        """
        self.generator = CaptionGenerator(model_path, num_styles, device=device)
        self.batch_size = batch_size
        self.device = device or self.generator.device
    
    def process_directory(
        self,
        image_dir: str,
        emotion_id: int,
        output_csv: str = "captions.csv",
        extensions: List[str] = None,
    ) -> Dict:
        """
        Process all images in a directory.
        
        Args:
            image_dir (str): Directory containing images
            emotion_id (int): Emotion category to apply
            output_csv (str): Output CSV filename. Default: "captions.csv"
            extensions (List[str]): Image extensions to look for. Default: common formats
        
        Returns:
            Dict: Processing results
        """
        if extensions is None:
            extensions = [".jpg", ".jpeg", ".png", ".bmp", ".gif"]
        
        # Find all images
        image_paths = []
        for ext in extensions:
            image_paths.extend(Path(image_dir).glob(f"*{ext}"))
            image_paths.extend(Path(image_dir).glob(f"*{ext.upper()}"))
        
        image_paths = sorted(list(set(str(p) for p in image_paths)))
        print(f"Found {len(image_paths)} images")
        
        # Generate captions
        captions = self.generator.generate_batch(
            image_paths,
            emotion_id,
            num_beams=5,
        )
        
        # Save results
        results = {
            "image_path": image_paths,
            "caption": captions,
            "emotion_id": [emotion_id] * len(image_paths),
        }
        
        if output_csv:
            try:
                import pandas as pd
                df = pd.DataFrame(results)
                df.to_csv(output_csv, index=False)
                print(f"Results saved to {output_csv}")
            except ImportError:
                print("pandas required for CSV export. Install with: pip install pandas")
        
        return results


# ============================================================================
# Utilities
# ============================================================================

def load_model_checkpoint(checkpoint_path: str, device: Optional[torch.device] = None):
    """
    Load trained model checkpoint.
    
    Args:
        checkpoint_path (str): Path to checkpoint file
        device (torch.device): Device to load to
    
    Returns:
        Tuple: (model, config)
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint.get("config", {})
    
    # Create model with config
    model = StyledGitWaveletModel(
        gamma_value=config.get("gamma_value", 1.0),
        num_styles=config.get("num_styles", 9),
    )
    
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()
    
    return model, config


def get_emotion_names(num_styles: int = 9) -> Dict[int, str]:
    """
    Get emotion category names.
    
    Args:
        num_styles (int): Number of emotion categories
    
    Returns:
        Dict: Mapping from emotion ID to name
    """
    emotion_names = {
        9: {
            0: "awe", 1: "contemplative", 2: "despondent",
            3: "energetic", 4: "gloomy", 5: "happy",
            6: "poetic", 7: "powerful", 8: "scary"
        },
        # Add more mappings as needed
    }
    
    if num_styles in emotion_names:
        return emotion_names[num_styles]
    else:
        return {i: f"emotion_{i}" for i in range(num_styles)}


# ============================================================================
# Demo Functions
# ============================================================================

def demo_single_image(
    image_path: str,
    model_path: str,
    emotion_id: int = 0,
):
    """
    Demo: Generate caption for a single image.
    
    Args:
        image_path (str): Path to image
        model_path (str): Path to model checkpoint
        emotion_id (int): Emotion category ID
    """
    print(f"Loading model from: {model_path}")
    generator = CaptionGenerator(model_path)
    
    print(f"Generating caption for: {image_path}")
    caption = generator.generate(image_path, emotion_id)
    
    print(f"\nImage: {image_path}")
    print(f"Emotion: {emotion_id}")
    print(f"Caption: {caption}\n")


def demo_batch_images(
    image_dir: str,
    model_path: str,
    emotion_id: int = 0,
):
    """
    Demo: Generate captions for all images in a directory.
    
    Args:
        image_dir (str): Directory with images
        model_path (str): Path to model checkpoint
        emotion_id (int): Emotion category ID
    """
    print(f"Loading model from: {model_path}")
    processor = BatchCaptionProcessor(model_path)
    
    print(f"Processing images in: {image_dir}")
    results = processor.process_directory(
        image_dir,
        emotion_id,
        output_csv="captions.csv"
    )
    
    print(f"\nGenerated {len(results['caption'])} captions")


if __name__ == "__main__":
    # Example usage
    print("Inference utilities for Styled-GIT caption generator")
    print("\nUsage example:")
    print("  from inference import CaptionGenerator")
    print("  generator = CaptionGenerator('model.pt')")
    print("  caption = generator.generate('image.jpg', emotion_id=3)")
    print("  print(caption)")

