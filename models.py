"""
Styled-GIT Model Components
Emotion-conditioned image captioning with CLIP encoder, GPT-2 decoder, and Fourier token mixing.
"""

import torch
import torch.nn as nn
from transformers import (
    CLIPVisionModel, 
    CLIPFeatureExtractor,
    GPT2LMHeadModel, 
    GPT2Tokenizer, 
    GPT2Config
)
from typing import Optional, Dict, Any


# ============================================================================
# Fourier Token Mixer
# ============================================================================

class FourierTokenMix(nn.Module):
    """
    FNet-style 1-D FFT token mixer for frequency-domain token processing.
    
    Features:
    • Operates along the *token* dimension (Nctx)
    • Single learnable scale parameter (γ)
    • Residual connection for safe insertion anywhere
    • Frequency-based feature mixing for enhanced representations
    
    Args:
        hidden_dim (int): Dimension of token embeddings
        gamma_value (float): Initial gamma scale value. Default: 1.0
    """
    
    def __init__(self, hidden_dim: int, gamma_value: float = 1.0):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        # Register as buffer so it moves with .to(device)
        self.register_buffer("gamma", torch.tensor(gamma_value))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply Fourier-based token mixing.
        
        Args:
            x (torch.Tensor): Input tokens of shape (B, Nctx, H)
        
        Returns:
            torch.Tensor: Mixed tokens of shape (B, Nctx, H)
        """
        # Normalize tokens
        x_hat = self.norm(x)
        
        # Apply 1D FFT along token dimension
        f = torch.fft.rfft(x_hat, dim=1)  # token-wise FFT
        
        # Convert back to time domain
        x_ifft = torch.fft.irfft(f, n=x_hat.size(1), dim=1)
        
        # Residual connection with learnable scale
        return x + self.gamma * x_ifft


# ============================================================================
# Main Model
# ============================================================================

class StyledGitWaveletModel(nn.Module):
    """
    Conditional emotion-based image captioning model combining:
    • CLIP vision encoder for robust image understanding
    • GPT-2 decoder with cross-attention for caption generation
    • Fourier token mixer for enhanced feature fusion
    • Style/emotion embeddings for conditioned generation
    
    Args:
        gamma_value (float): Fourier mixer gamma parameter
        clip_model_name (str): CLIP model identifier. Default: "openai/clip-vit-base-patch32"
        decoder_model_name (str): GPT-2 model identifier. Default: "gpt2"
        num_styles (int): Number of emotion/style categories. Default: 9
        use_wavelets (bool): Whether to use wavelet branch. Default: False (not implemented)
        wav_levels (int): Wavelet decomposition levels. Default: 1
    """
    
    def __init__(
        self,
        gamma_value: float,
        clip_model_name: str = "openai/clip-vit-base-patch32",
        decoder_model_name: str = "gpt2",
        num_styles: int = 9,
        use_wavelets: bool = False,
        wav_levels: int = 1,
    ):
        super().__init__()
        
        # ===== Vision Encoder (CLIP) =====
        self.vision_encoder = CLIPVisionModel.from_pretrained(clip_model_name)
        clip_dim = self.vision_encoder.config.hidden_size
        
        # ===== Tokenizer =====
        self.tokenizer = GPT2Tokenizer.from_pretrained(decoder_model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # ===== Language Decoder (GPT-2 with cross-attention) =====
        cfg = GPT2Config.from_pretrained(decoder_model_name)
        cfg.add_cross_attention = True
        self.decoder = GPT2LMHeadModel.from_pretrained(decoder_model_name, config=cfg)
        hidden_dim = self.decoder.config.n_embd
        
        # ===== Projection Layers =====
        self.visual_proj = None
        if clip_dim != hidden_dim:
            self.visual_proj = nn.Linear(clip_dim, hidden_dim)
        
        # ===== Style/Emotion Embeddings =====
        self.style_embed = nn.Embedding(num_styles, hidden_dim)
        
        # ===== Fourier Token Mixer =====
        self.token_mixer = FourierTokenMix(hidden_dim, gamma_value)
        
        # Configuration
        self.use_wave = use_wavelets
        self.wav_levels = wav_levels
        self.num_styles = num_styles
        self.hidden_dim = hidden_dim
    
    def encode_image(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        Encode image using CLIP vision encoder.
        
        Args:
            pixel_values (torch.Tensor): Image tensor of shape (B, 3, 224, 224)
        
        Returns:
            torch.Tensor: Image encodings of shape (B, Nvis, hidden_dim)
        """
        vis = self.vision_encoder(pixel_values=pixel_values).last_hidden_state
        if self.visual_proj is not None:
            vis = self.visual_proj(vis)
        return vis
    
    def forward(
        self,
        pixel_values: torch.Tensor,          # (B, 3, H, W)
        style_ids: torch.Tensor,             # (B,)
        input_ids: torch.Tensor,             # (B, L)
        attention_mask: torch.Tensor,        # (B, L)
        return_dict: bool = True,
    ) -> torch.Tensor:
        """
        Forward pass for training/evaluation.
        
        Args:
            pixel_values (torch.Tensor): Batch of images (B, 3, 224, 224)
            style_ids (torch.Tensor): Emotion category IDs (B,)
            input_ids (torch.Tensor): Caption token IDs (B, L)
            attention_mask (torch.Tensor): Attention mask for captions (B, L)
            return_dict (bool): Whether to return dict. Default: True
        
        Returns:
            torch.Tensor: Logits for caption generation (B, L-1, vocab_size)
        """
        # ===== Build Encoder Context =====
        # Style embeddings: (B, 1, H)
        style_tok = self.style_embed(style_ids).unsqueeze(1)
        
        # Image embeddings: (B, Nv, H)
        vis_tok = self.encode_image(pixel_values)
        
        # Concatenate context parts
        ctx_parts = [style_tok, vis_tok]
        encoder_hidden = torch.cat(ctx_parts, dim=1)  # (B, Nctx, H)
        
        # Apply Fourier token mixer
        encoder_hidden = self.token_mixer(encoder_hidden)  # (B, Nctx, H)
        
        # ===== Prepare Decoder Inputs =====
        # Shift input for teacher forcing
        dec_inp = input_ids[:, :-1]
        dec_mask = attention_mask[:, :-1]
        
        # ===== Decoder Forward Pass =====
        dec_out = self.decoder(
            input_ids=dec_inp,
            attention_mask=dec_mask,
            encoder_hidden_states=encoder_hidden,
            encoder_attention_mask=None,
            return_dict=return_dict
        )
        
        return dec_out.logits  # (B, L-1, vocab_size)
    
    def generate_caption(
        self,
        pixel_values: torch.Tensor,
        style_id: torch.Tensor,
        max_length: int = 50,
        num_beams: int = 5,
        temperature: float = 1.0,
        do_sample: bool = False,
    ) -> str:
        """
        Generate caption for a single image with given emotion style.
        
        Args:
            pixel_values (torch.Tensor): Image tensor (1, 3, 224, 224)
            style_id (torch.Tensor): Emotion category ID (1,)
            max_length (int): Maximum caption length. Default: 50
            num_beams (int): Number of beams for beam search. Default: 5
            temperature (float): Sampling temperature. Default: 1.0
            do_sample (bool): Whether to use sampling. Default: False
        
        Returns:
            str: Generated caption
        """
        self.eval()
        
        with torch.no_grad():
            # Encode image and style
            style_embed = self.style_embed(style_id).unsqueeze(1)  # (1, 1, H)
            image_embeds = self.encode_image(pixel_values)  # (1, Nvis, H)
            
            # Combine context
            encoder_hidden = torch.cat([style_embed, image_embeds], dim=1)
            
            # Prepare BOS token
            if self.tokenizer.bos_token_id is None:
                self.tokenizer.add_special_tokens({'bos_token': '<|startoftext|>'})
                self.decoder.resize_token_embeddings(len(self.tokenizer))
            
            bos_token_id = self.tokenizer.bos_token_id or self.tokenizer.eos_token_id
            input_ids = torch.tensor([[bos_token_id]], device=pixel_values.device)
            
            # Generate
            generated_ids = self.decoder.generate(
                input_ids=input_ids,
                encoder_hidden_states=encoder_hidden,
                pad_token_id=self.tokenizer.eos_token_id,
                max_length=max_length,
                num_beams=num_beams,
                temperature=temperature,
                do_sample=do_sample,
                early_stopping=True,
            )
            
            # Decode to text
            caption = self.tokenizer.decode(generated_ids[0], skip_special_tokens=True)
            return caption


# ============================================================================
# Helper Functions
# ============================================================================

def create_model(
    gamma_value: float = 1.0,
    num_styles: int = 9,
    device: Optional[torch.device] = None,
    **kwargs
) -> StyledGitWaveletModel:
    """
    Factory function to create and initialize the model.
    
    Args:
        gamma_value (float): Fourier mixer parameter. Default: 1.0
        num_styles (int): Number of emotion categories. Default: 9
        device (torch.device): Device to place model on. Default: None
        **kwargs: Additional model configuration parameters
    
    Returns:
        StyledGitWaveletModel: Initialized model
    """
    model = StyledGitWaveletModel(
        gamma_value=gamma_value,
        num_styles=num_styles,
        **kwargs
    )
    
    if device is not None:
        model = model.to(device)
    
    return model


def get_model_parameters(model: nn.Module) -> Dict[str, Any]:
    """
    Get model architecture parameters for logging.
    
    Args:
        model (nn.Module): The model
    
    Returns:
        Dict[str, Any]: Configuration parameters
    """
    return {
        "num_styles": model.num_styles,
        "hidden_dim": model.hidden_dim,
        "num_parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }


if __name__ == "__main__":
    # Quick test
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Create model
    model = create_model(gamma_value=0.5, num_styles=9, device=device)
    
    print("Model created successfully!")
    print(get_model_parameters(model))
    
    # Test forward pass
    batch_size = 2
    pixel_values = torch.randn(batch_size, 3, 224, 224, device=device)
    style_ids = torch.randint(0, 9, (batch_size,), device=device)
    input_ids = torch.randint(0, 50257, (batch_size, 30), device=device)
    attention_mask = torch.ones(batch_size, 30, device=device)
    
    with torch.no_grad():
        logits = model(pixel_values, style_ids, input_ids, attention_mask)
    
    print(f"Output logits shape: {logits.shape}")
    print("Forward pass successful!")

