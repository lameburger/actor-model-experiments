"""
Vision Transformer-based frame predictor for excavator operation.

Takes a current frame and joystick action tokens, predicts the frame
at a future timestep.
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple

from .layers import (
    PatchEmbedding,
    ActionEmbedding,
    TransformerBlock,
    Decoder,
    PositionalEncoding,
)


class ViTPredictor(nn.Module):
    """
    Vision Transformer encoder-decoder for action-conditioned frame prediction.
    
    Architecture:
    1. Patch embedding for input image
    2. Action token embedding for joystick inputs
    3. Concatenate patches + action tokens
    4. Transformer encoder blocks
    5. CNN decoder to generate output image
    """
    
    def __init__(
        self,
        img_size: Tuple[int, int] = (256, 144),
        patch_size: int = 16,
        in_channels: int = 3,
        embed_dim: int = 384,
        depth: int = 6,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        num_action_bins: int = 256,
        num_action_channels: int = 4,
    ):
        """
        Args:
            img_size: Input image size (width, height)
            patch_size: Size of each patch
            in_channels: Number of input channels (3 for RGB)
            embed_dim: Embedding dimension
            depth: Number of transformer blocks
            num_heads: Number of attention heads
            mlp_ratio: MLP hidden dim ratio
            dropout: Dropout rate
            num_action_bins: Number of bins for action tokenization
            num_action_channels: Number of joystick channels (4)
        """
        super().__init__()
        
        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.num_action_channels = num_action_channels
        
        # Patch embedding
        self.patch_embed = PatchEmbedding(
            img_size=img_size,
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=embed_dim,
        )
        self.num_patches = self.patch_embed.num_patches
        
        # Action token embedding
        self.action_embed = ActionEmbedding(
            num_bins=num_action_bins,
            embed_dim=embed_dim,
            num_channels=num_action_channels,
        )
        
        # Positional encoding for patches + action tokens
        self.pos_embed = PositionalEncoding(
            num_patches=self.num_patches,
            num_action_tokens=num_action_channels,
            embed_dim=embed_dim,
        )
        
        # Dropout after embeddings
        self.embed_dropout = nn.Dropout(dropout)
        
        # Transformer encoder blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
            )
            for _ in range(depth)
        ])
        
        # Final layer norm
        self.norm = nn.LayerNorm(embed_dim)
        
        # Decoder to generate output image
        self.decoder = Decoder(
            embed_dim=embed_dim,
            img_size=img_size,
            patch_size=patch_size,
            out_channels=in_channels,
        )
        
        # Initialize weights
        self._init_weights()
        
    def _init_weights(self):
        """Initialize model weights."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def encode(
        self,
        frame: torch.Tensor,
        action_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """
        Encode frame and actions through transformer.
        
        Args:
            frame: Input image (B, C, H, W)
            action_tokens: Joystick tokens (B, 4)
        
        Returns:
            Encoded features (B, num_patches + num_actions, embed_dim)
        """
        # Embed patches: (B, C, H, W) -> (B, num_patches, embed_dim)
        x = self.patch_embed(frame)
        
        # Embed actions: (B, 4) -> (B, 4, embed_dim)
        action_emb = self.action_embed(action_tokens)
        
        # Concatenate patches and action tokens
        # (B, num_patches, D) + (B, 4, D) -> (B, num_patches + 4, D)
        x = torch.cat([x, action_emb], dim=1)
        
        # Add positional encoding
        x = self.pos_embed(x)
        x = self.embed_dropout(x)
        
        # Apply transformer blocks
        for block in self.blocks:
            x = block(x)
        
        x = self.norm(x)
        
        return x
    
    def decode(self, features: torch.Tensor) -> torch.Tensor:
        """
        Decode features to output image.
        
        Args:
            features: Encoded features (B, num_patches + num_actions, embed_dim)
        
        Returns:
            Output image (B, C, H, W)
        """
        # Extract only patch features (remove action tokens at the end)
        patch_features = features[:, :self.num_patches, :]
        
        # Decode to image
        output = self.decoder(patch_features)
        
        return output
    
    def forward(
        self,
        frame: torch.Tensor,
        action_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """
        Predict future frame given current frame and action.
        
        Args:
            frame: Current frame (B, C, H, W) normalized to [0, 1]
            action_tokens: Tokenized joystick values (B, 4)
        
        Returns:
            Predicted future frame (B, C, H, W) in [0, 1]
        """
        features = self.encode(frame, action_tokens)
        output = self.decode(features)
        return output
    
    def get_num_params(self) -> int:
        """Get total number of parameters."""
        return sum(p.numel() for p in self.parameters())
    
    def get_num_trainable_params(self) -> int:
        """Get number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def create_small_vit_predictor(**kwargs) -> ViTPredictor:
    """Create small ViT predictor with default config."""
    default_config = {
        'img_size': (256, 144),
        'patch_size': 16,
        'embed_dim': 384,
        'depth': 6,
        'num_heads': 6,
        'mlp_ratio': 4.0,
        'dropout': 0.1,
    }
    default_config.update(kwargs)
    return ViTPredictor(**default_config)


def create_tiny_vit_predictor(**kwargs) -> ViTPredictor:
    """Create tiny ViT predictor for faster experimentation."""
    default_config = {
        'img_size': (256, 144),
        'patch_size': 16,
        'embed_dim': 192,
        'depth': 4,
        'num_heads': 3,
        'mlp_ratio': 4.0,
        'dropout': 0.1,
    }
    default_config.update(kwargs)
    return ViTPredictor(**default_config)


if __name__ == "__main__":
    # Test the model
    print("Testing ViTPredictor...")
    
    # Create model
    model = create_small_vit_predictor()
    print(f"\nModel created:")
    print(f"  Total parameters: {model.get_num_params():,}")
    print(f"  Trainable parameters: {model.get_num_trainable_params():,}")
    
    # Test forward pass
    batch_size = 2
    frame = torch.randn(batch_size, 3, 144, 256)  # (B, C, H, W)
    action_tokens = torch.randint(0, 256, (batch_size, 4))
    
    print(f"\nInput shapes:")
    print(f"  Frame: {frame.shape}")
    print(f"  Action tokens: {action_tokens.shape}")
    
    # Forward pass
    with torch.no_grad():
        output = model(frame, action_tokens)
    
    print(f"\nOutput shape: {output.shape}")
    print(f"Output range: [{output.min():.3f}, {output.max():.3f}]")
    
    # Test tiny model
    print("\n" + "="*50)
    print("Testing Tiny ViTPredictor...")
    tiny_model = create_tiny_vit_predictor()
    print(f"  Total parameters: {tiny_model.get_num_params():,}")
    
    with torch.no_grad():
        tiny_output = tiny_model(frame, action_tokens)
    print(f"  Output shape: {tiny_output.shape}")
