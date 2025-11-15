"""
Evaluation utilities for Styled-GIT captions.
Includes BLEU score, semantic similarity, and other metrics.
"""

import torch
import torch.nn as nn
from transformers import GPT2Tokenizer, CLIPFeatureExtractor
import numpy as np
from typing import List, Dict, Tuple, Optional
from tqdm import tqdm
import os

from models import StyledGitWaveletModel
from dataset import create_dataloader, load_csv_data


# ============================================================================
# BLEU Score Evaluation
# ============================================================================

def compute_bleu_score(
    predictions: List[str],
    references: List[List[str]],
) -> float:
    """
    Compute BLEU-4 score for caption evaluation.
    
    Args:
        predictions (List[str]): Generated captions
        references (List[List[str]]): Reference captions (multiple per image)
    
    Returns:
        float: BLEU-4 score
    """
    try:
        from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
    except ImportError:
        raise ImportError("nltk required. Install with: pip install nltk")
    
    # Tokenize
    pred_tokens = [pred.lower().split() for pred in predictions]
    ref_tokens = [[ref.lower().split() for ref in refs] for refs in references]
    
    # Compute BLEU-4
    smoothing = SmoothingFunction().method7
    bleu_score = corpus_bleu(
        ref_tokens,
        pred_tokens,
        weights=(0.25, 0.25, 0.25, 0.25),
        smoothing_function=smoothing
    )
    
    return bleu_score


# ============================================================================
# Semantic Similarity
# ============================================================================

class SemanticSimilarityEvaluator:
    """Compute semantic similarity between captions using embeddings."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize evaluator.
        
        Args:
            model_name (str): Sentence transformer model name. Default: all-MiniLM-L6-v2
        """
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError(
                "sentence-transformers required. "
                "Install with: pip install sentence-transformers"
            )
        
        self.model = SentenceTransformer(model_name)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self.model.to(self.device)
    
    def compute_similarity(
        self,
        predictions: List[str],
        references: List[str],
    ) -> Tuple[float, np.ndarray]:
        """
        Compute cosine similarity between predictions and references.
        
        Args:
            predictions (List[str]): Generated captions
            references (List[str]): Reference captions
        
        Returns:
            Tuple: (mean_similarity, similarity_matrix)
        """
        # Encode
        pred_embeddings = self.model.encode(predictions, convert_to_tensor=True)
        ref_embeddings = self.model.encode(references, convert_to_tensor=True)
        
        # Compute cosine similarity
        from torch.nn.functional import cosine_similarity
        similarities = cosine_similarity(pred_embeddings, ref_embeddings).cpu().numpy()
        
        # If 1D, take mean
        if similarities.ndim == 1:
            mean_similarity = float(np.mean(similarities))
        else:
            mean_similarity = float(np.mean(np.diag(similarities)))
        
        return mean_similarity, similarities


# ============================================================================
# Perplexity Evaluation
# ============================================================================

def compute_perplexity(
    model: nn.Module,
    tokenizer: GPT2Tokenizer,
    texts: List[str],
    device: torch.device,
    max_length: int = 50,
) -> float:
    """
    Compute perplexity of captions using language model.
    
    Args:
        model (nn.Module): Language model
        tokenizer: Tokenizer
        texts (List[str]): Caption texts
        device (torch.device): Device
        max_length (int): Max sequence length
    
    Returns:
        float: Mean perplexity
    """
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    
    with torch.no_grad():
        for text in texts:
            inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
            input_ids = inputs["input_ids"].to(device)
            
            outputs = model(input_ids)
            logits = outputs.logits
            
            # Compute loss
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = input_ids[..., 1:].contiguous()
            
            loss_fn = nn.CrossEntropyLoss(reduction='mean')
            loss = loss_fn(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
            
            total_loss += loss.item() * shift_labels.numel()
            total_tokens += shift_labels.numel()
    
    mean_loss = total_loss / total_tokens
    perplexity = np.exp(mean_loss)
    
    return perplexity


# ============================================================================
# Comprehensive Evaluator
# ============================================================================

class CaptionEvaluator:
    """Full evaluation pipeline for caption model."""
    
    def __init__(
        self,
        model_path: str,
        num_styles: int = 9,
        gamma_value: float = 1.0,
        device: Optional[torch.device] = None,
    ):
        """
        Initialize evaluator.
        
        Args:
            model_path (str): Path to model checkpoint
            num_styles (int): Number of emotion categories
            gamma_value (float): Fourier mixer gamma
            device (torch.device): Device to use
        """
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load model
        self.model = StyledGitWaveletModel(
            gamma_value=gamma_value,
            num_styles=num_styles,
        )
        
        if os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location=self.device)
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                self.model.load_state_dict(checkpoint["model_state_dict"])
            else:
                self.model.load_state_dict(checkpoint)
            print(f"Loaded model from {model_path}")
        
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # Initialize utilities
        self.tokenizer = self.model.tokenizer
        self.feature_extractor = CLIPFeatureExtractor.from_pretrained(
            "openai/clip-vit-base-patch32"
        )
        self.similarity_evaluator = SemanticSimilarityEvaluator()
    
    @torch.no_grad()
    def generate_captions(
        self,
        dataloader,
        num_beams: int = 5,
    ) -> Tuple[List[str], List[str]]:
        """
        Generate captions for all samples in dataloader.
        
        Args:
            dataloader: DataLoader with image batches
            num_beams (int): Beam search width
        
        Returns:
            Tuple: (generated_captions, reference_captions)
        """
        generated_captions = []
        reference_captions = []
        
        for batch in tqdm(dataloader, desc="Generating captions"):
            pixel_values = batch["pixel_values"].to(self.device)
            style_ids = batch["style_ids"].to(self.device)
            input_ids = batch["input_ids"].to(self.device)
            
            # Prepare encoder context
            style_embed = self.model.style_embed(style_ids).unsqueeze(1)
            image_embeds = self.model.encode_image(pixel_values)
            encoder_hidden = torch.cat([style_embed, image_embeds], dim=1)
            
            # Generate
            if self.tokenizer.bos_token_id is None:
                self.tokenizer.add_special_tokens({'bos_token': '<|startoftext|>'})
                self.model.decoder.resize_token_embeddings(len(self.tokenizer))
            
            bos_token_id = self.tokenizer.bos_token_id or self.tokenizer.eos_token_id
            bos_input = torch.full(
                (pixel_values.size(0), 1),
                bos_token_id,
                dtype=torch.long,
                device=self.device
            )
            
            generated_ids = self.model.decoder.generate(
                input_ids=bos_input,
                encoder_hidden_states=encoder_hidden,
                pad_token_id=self.tokenizer.eos_token_id,
                max_length=50,
                num_beams=num_beams,
                early_stopping=True,
            )
            
            # Decode
            batch_captions = self.tokenizer.batch_decode(
                generated_ids,
                skip_special_tokens=True
            )
            batch_refs = self.tokenizer.batch_decode(
                input_ids,
                skip_special_tokens=True
            )
            
            generated_captions.extend(batch_captions)
            reference_captions.extend(batch_refs)
        
        return generated_captions, reference_captions
    
    def evaluate(
        self,
        val_csv: str,
        compute_bleu: bool = True,
        compute_similarity: bool = True,
        compute_perplexity: bool = False,
    ) -> Dict:
        """
        Full evaluation on validation set.
        
        Args:
            val_csv (str): Path to validation CSV
            compute_bleu (bool): Compute BLEU score. Default: True
            compute_similarity (bool): Compute semantic similarity. Default: True
            compute_perplexity (bool): Compute perplexity. Default: False
        
        Returns:
            Dict: Evaluation results
        """
        print("\n" + "="*60)
        print("Starting evaluation...")
        print("="*60 + "\n")
        
        results = {}
        
        # Load data
        print("Loading validation data...")
        image_paths, captions, emotions = load_csv_data(val_csv, max_samples=500)
        
        # Create dataloader
        dataloader = create_dataloader(
            image_paths,
            captions,
            emotions,
            self.tokenizer,
            batch_size=32,
            shuffle=False,
            num_workers=0,
        )
        
        # Generate captions
        print("\nGenerating captions...")
        generated, references = self.generate_captions(dataloader)
        
        # Compute BLEU
        if compute_bleu:
            print("Computing BLEU-4 score...")
            bleu_score = compute_bleu_score(
                generated,
                [[ref] for ref in references]  # Single reference per image
            )
            results["bleu_score"] = bleu_score
            print(f"BLEU-4 Score: {bleu_score:.4f}")
        
        # Compute semantic similarity
        if compute_similarity:
            print("Computing semantic similarity...")
            mean_sim, _ = self.similarity_evaluator.compute_similarity(
                generated,
                references
            )
            results["semantic_similarity"] = mean_sim
            print(f"Mean Semantic Similarity: {mean_sim:.4f}")
        
        # Compute perplexity
        if compute_perplexity:
            print("Computing perplexity...")
            perplexity = compute_perplexity(
                self.model.decoder,
                self.tokenizer,
                generated,
                self.device,
            )
            results["perplexity"] = perplexity
            print(f"Perplexity: {perplexity:.4f}")
        
        # Store predictions
        results["generated_captions"] = generated
        results["reference_captions"] = references
        
        print("\n" + "="*60)
        print("Evaluation completed!")
        print("="*60 + "\n")
        
        return results


# ============================================================================
# Batch Evaluation
# ============================================================================

def evaluate_multiple_checkpoints(
    checkpoint_dir: str,
    val_csv: str,
    num_styles: int = 9,
) -> Dict:
    """
    Evaluate multiple model checkpoints.
    
    Args:
        checkpoint_dir (str): Directory containing checkpoints
        val_csv (str): Validation CSV path
        num_styles (int): Number of emotion categories
    
    Returns:
        Dict: Results for each checkpoint
    """
    results = {}
    
    # Find all checkpoints
    checkpoints = [f for f in os.listdir(checkpoint_dir) if f.endswith('.pt')]
    
    for ckpt in sorted(checkpoints):
        ckpt_path = os.path.join(checkpoint_dir, ckpt)
        print(f"\nEvaluating: {ckpt}")
        
        evaluator = CaptionEvaluator(
            ckpt_path,
            num_styles=num_styles,
        )
        
        eval_results = evaluator.evaluate(val_csv)
        results[ckpt] = eval_results
    
    return results


if __name__ == "__main__":
    # Example usage
    print("Evaluation utilities for Styled-GIT captions")
    print("\nUsage example:")
    print("  from evaluate import CaptionEvaluator")
    print("  evaluator = CaptionEvaluator('model.pt')")
    print("  results = evaluator.evaluate('val.csv')")
    print("  print(results)")

