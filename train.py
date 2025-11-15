"""
Training script for Styled-GIT Emotion Captioning model.
Supports both single-GPU and distributed training.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from transformers import GPT2Tokenizer, get_linear_schedule_with_warmup
import argparse
import os
import pandas as pd
import numpy as np
from tqdm import tqdm
from typing import Dict, Tuple, Optional
import json
from datetime import datetime

from models import StyledGitWaveletModel, create_model
from dataset import create_dataloader, load_csv_data


# ============================================================================
# Configuration
# ============================================================================

class Config:
    """Training configuration."""
    
    def __init__(self, args=None):
        # Model parameters
        self.gamma_value = 1.0
        self.num_styles = 9
        self.clip_model = "openai/clip-vit-base-patch32"
        self.decoder_model = "gpt2"
        self.max_length = 50
        self.image_size = 224
        
        # Training parameters
        self.num_epochs = 50
        self.batch_size = 64
        self.learning_rate = 5e-5
        self.weight_decay = 1e-4
        self.warmup_steps = 500
        self.accumulation_steps = 1
        
        # Data parameters
        self.train_csv = "dataset/train.csv"
        self.val_csv = "dataset/val.csv"
        self.image_col = "image_file"
        self.caption_col = "utterance"
        self.emotion_col = "emotion_label"
        self.language_filter = "english"
        
        # Output parameters
        self.output_dir = "./checkpoints"
        self.save_every = 5
        self.eval_every = 1
        self.seed = 42
        
        # Hardware parameters
        self.num_workers = 4
        self.mixed_precision = False
        self.gradient_clipping = 1.0
        
        # Update from args if provided
        if args:
            for key, value in vars(args).items():
                if hasattr(self, key):
                    setattr(self, key, value)
        
        # Create output directory
        os.makedirs(self.output_dir, exist_ok=True)
    
    def to_dict(self) -> Dict:
        """Convert config to dictionary."""
        return {k: v for k, v in self.__dict__.items() if not k.startswith('_')}
    
    def save(self, path: str):
        """Save config to JSON."""
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
        print(f"Config saved to {path}")


# ============================================================================
# Training Utilities
# ============================================================================

def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Get the device to use."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Count model parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


# ============================================================================
# Training Loop
# ============================================================================

class Trainer:
    """Model trainer."""
    
    def __init__(
        self,
        model: nn.Module,
        tokenizer,
        device: torch.device,
        config: Config,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.config = config
        
        # Optimizer and scheduler
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        
        # Loss function
        self.loss_fn = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)
        
        # Training state
        self.train_losses = []
        self.val_losses = []
        self.best_val_loss = float('inf')
        self.current_epoch = 0
        
        print(f"Trainer initialized on device: {device}")
        print(f"Model parameters: {count_parameters(model)}")
    
    def train_epoch(self, dataloader: DataLoader) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        
        pbar = tqdm(dataloader, desc=f"Epoch {self.current_epoch + 1} [Train]")
        for batch_idx, batch in enumerate(pbar):
            pixel_values = batch["pixel_values"].to(self.device)
            style_ids = batch["style_ids"].to(self.device)
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            
            # Forward pass
            logits = self.model(
                pixel_values=pixel_values,
                style_ids=style_ids,
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            
            # Compute loss
            # Shift targets for teacher forcing
            target_ids = input_ids[:, 1:].contiguous()
            loss = self.loss_fn(
                logits.view(-1, logits.size(-1)),
                target_ids.view(-1)
            )
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            if self.config.gradient_clipping > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.gradient_clipping
                )
            
            # Optimizer step
            self.optimizer.step()
            self.optimizer.zero_grad()
            
            total_loss += loss.item()
            pbar.set_postfix({"loss": loss.item():.4f})
        
        epoch_loss = total_loss / len(dataloader)
        self.train_losses.append(epoch_loss)
        return epoch_loss
    
    @torch.no_grad()
    def eval_epoch(self, dataloader: DataLoader) -> float:
        """Evaluate for one epoch."""
        self.model.eval()
        total_loss = 0.0
        
        pbar = tqdm(dataloader, desc=f"Epoch {self.current_epoch + 1} [Val]")
        for batch in pbar:
            pixel_values = batch["pixel_values"].to(self.device)
            style_ids = batch["style_ids"].to(self.device)
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            
            # Forward pass
            logits = self.model(
                pixel_values=pixel_values,
                style_ids=style_ids,
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            
            # Compute loss
            target_ids = input_ids[:, 1:].contiguous()
            loss = self.loss_fn(
                logits.view(-1, logits.size(-1)),
                target_ids.view(-1)
            )
            
            total_loss += loss.item()
            pbar.set_postfix({"loss": loss.item():.4f})
        
        epoch_loss = total_loss / len(dataloader)
        self.val_losses.append(epoch_loss)
        return epoch_loss
    
    def save_checkpoint(self, name: str = ""):
        """Save model checkpoint."""
        checkpoint = {
            "epoch": self.current_epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "config": self.config.to_dict(),
        }
        
        path = os.path.join(
            self.config.output_dir,
            f"checkpoint{name}_epoch{self.current_epoch:03d}.pt"
        )
        torch.save(checkpoint, path)
        print(f"Checkpoint saved: {path}")
        
        return path
    
    def load_checkpoint(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.current_epoch = checkpoint["epoch"]
        self.train_losses = checkpoint["train_losses"]
        self.val_losses = checkpoint["val_losses"]
        print(f"Checkpoint loaded: {path}")
    
    def train(
        self,
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader] = None,
    ):
        """Full training loop."""
        print("\n" + "="*80)
        print("Starting training...")
        print("="*80 + "\n")
        
        for epoch in range(self.config.num_epochs):
            self.current_epoch = epoch
            
            # Train
            train_loss = self.train_epoch(train_dataloader)
            print(f"Epoch {epoch + 1}/{self.config.num_epochs} - Train Loss: {train_loss:.4f}")
            
            # Validate
            if val_dataloader and epoch % self.config.eval_every == 0:
                val_loss = self.eval_epoch(val_dataloader)
                print(f"Epoch {epoch + 1}/{self.config.num_epochs} - Val Loss: {val_loss:.4f}")
                
                # Save best model
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.save_checkpoint("_best")
            
            # Save periodically
            if (epoch + 1) % self.config.save_every == 0:
                self.save_checkpoint()
            
            print()
        
        # Save final model
        self.save_checkpoint("_final")
        self.save_losses_csv()
        print("\nTraining completed!")
    
    def save_losses_csv(self):
        """Save loss history to CSV."""
        df = pd.DataFrame({
            "epoch": range(len(self.train_losses)),
            "train_loss": self.train_losses,
            "val_loss": self.val_losses if self.val_losses else [None] * len(self.train_losses),
        })
        path = os.path.join(self.config.output_dir, "training_history.csv")
        df.to_csv(path, index=False)
        print(f"Loss history saved: {path}")


# ============================================================================
# Main
# ============================================================================

def main():
    """Main training script."""
    parser = argparse.ArgumentParser(description="Train Styled-GIT model")
    
    # Model args
    parser.add_argument("--gamma_value", type=float, default=1.0)
    parser.add_argument("--num_styles", type=int, default=9)
    parser.add_argument("--max_length", type=int, default=50)
    
    # Training args
    parser.add_argument("--num_epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--num_workers", type=int, default=4)
    
    # Data args
    parser.add_argument("--train_csv", type=str, default="dataset/train.csv")
    parser.add_argument("--val_csv", type=str, default="dataset/val.csv")
    
    # Output args
    parser.add_argument("--output_dir", type=str, default="./checkpoints")
    parser.add_argument("--save_config", action="store_true")
    
    args = parser.parse_args()
    
    # Setup
    set_seed(42)
    device = get_device()
    config = Config(args)
    
    print(f"Device: {device}")
    print(f"Timestamp: {datetime.now()}")
    print(f"Config: {config.to_dict()}\n")
    
    # Load data
    print("Loading training data...")
    train_paths, train_captions, train_emotions = load_csv_data(
        config.train_csv,
        max_samples=10000  # Limit for quick testing
    )
    
    print("Loading validation data...")
    val_paths, val_captions, val_emotions = load_csv_data(
        config.val_csv,
        max_samples=1000  # Limit for quick testing
    )
    
    # Initialize tokenizer
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    
    # Create dataloaders
    print("Creating dataloaders...")
    train_loader = create_dataloader(
        train_paths, train_captions, train_emotions,
        tokenizer,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        shuffle=True,
    )
    
    val_loader = create_dataloader(
        val_paths, val_captions, val_emotions,
        tokenizer,
        batch_size=config.batch_size // 4,
        num_workers=config.num_workers,
        shuffle=False,
    ) if val_paths else None
    
    # Create model
    print("Creating model...")
    model = create_model(
        gamma_value=config.gamma_value,
        num_styles=config.num_styles,
        device=device,
    )
    
    # Create trainer
    trainer = Trainer(model, tokenizer, device, config)
    
    # Save config
    if args.save_config:
        config.save(os.path.join(config.output_dir, "config.json"))
    
    # Train
    trainer.train(train_loader, val_loader)


if __name__ == "__main__":
    main()

