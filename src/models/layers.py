"""
Custom layers for the ViT-based frame predictor.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
import math
from typing import Optional


class PatchEmbedding(nn.Module):
    """
    Convert image into patch embeddings.
    
    Takes a (B, C, H, W) image and outputs (B, num_patches, embed_dim) embeddings.
    """
    
    def __init__(
        self,
        img_size: tuple = (256, 144),
        patch_size: int = 16,
        in_channels: int = 3,
        embed_dim: int = 384,
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        
        # Calculate number of patches
        self.num_patches_w = img_size[0] // patch_size  # 256 / 16 = 16
        self.num_patches_h = img_size[1] // patch_size  # 144 / 16 = 9
        self.num_patches = self.num_patches_w * self.num_patches_h  # 144
        
        # Patch embedding via convolution
        self.proj = nn.Conv2d(
            in_channels, embed_dim,
            kernel_size=patch_size, stride=patch_size
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input image (B, C, H, W)
        
        Returns:
            Patch embeddings (B, num_patches, embed_dim)
        """
        # Project patches: (B, C, H, W) -> (B, embed_dim, H/patch, W/patch)
        x = self.proj(x)
        
        # Flatten spatial dimensions: (B, embed_dim, H', W') -> (B, num_patches, embed_dim)
        x = rearrange(x, 'b c h w -> b (h w) c')
        
        return x


class MultiHeadAttention(nn.Module):
    """Multi-head self-attention mechanism."""
    
    def __init__(
        self,
        embed_dim: int = 384,
        num_heads: int = 6,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: Input tensor (B, N, embed_dim)
            mask: Optional attention mask
        
        Returns:
            Output tensor (B, N, embed_dim)
        """
        B, N, C = x.shape
        
        # Generate Q, K, V
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, heads, N, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Attention scores
        attn = (q @ k.transpose(-2, -1)) * self.scale
        
        if mask is not None:
            attn = attn.masked_fill(mask == 0, float('-inf'))
        
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        
        # Apply attention to values
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        
        return x


class MLP(nn.Module):
    """Feed-forward network in transformer block."""
    
    def __init__(
        self,
        embed_dim: int = 384,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        hidden_dim = int(embed_dim * mlp_ratio)
        
        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


class TransformerBlock(nn.Module):
    """Standard transformer encoder block."""
    
    def __init__(
        self,
        embed_dim: int = 384,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadAttention(embed_dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = MLP(embed_dim, mlp_ratio, dropout)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-norm architecture
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class Decoder(nn.Module):
    """
    CNN decoder to upsample transformer features back to image space.
    
    Takes (B, num_patches, embed_dim) and outputs (B, 3, H, W).
    """
    
    def __init__(
        self,
        embed_dim: int = 384,
        img_size: tuple = (256, 144),
        patch_size: int = 16,
        out_channels: int = 3,
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        
        # Spatial dimensions after patch embedding
        self.h = img_size[1] // patch_size  # 9
        self.w = img_size[0] // patch_size  # 16
        
        # Progressive upsampling layers
        # Start from (B, embed_dim, 9, 16) -> (B, 3, 144, 256)
        self.decoder = nn.Sequential(
            # (embed_dim, 9, 16) -> (256, 18, 32)
            nn.ConvTranspose2d(embed_dim, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            
            # (256, 18, 32) -> (128, 36, 64)
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            # (128, 36, 64) -> (64, 72, 128)
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            # (64, 72, 128) -> (32, 144, 256)
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            # Final conv to get RGB output
            nn.Conv2d(32, out_channels, kernel_size=3, padding=1),
            nn.Sigmoid(),  # Output in [0, 1]
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Transformer output (B, num_patches, embed_dim)
               Note: This should NOT include action tokens
        
        Returns:
            Decoded image (B, 3, H, W)
        """
        B = x.shape[0]
        
        # Reshape to spatial: (B, num_patches, embed_dim) -> (B, embed_dim, h, w)
        x = rearrange(x, 'b (h w) c -> b c h w', h=self.h, w=self.w)
        
        # Decode
        x = self.decoder(x)
        
        return x


class ActionEmbedding(nn.Module):
    """
    Embed discrete action tokens into continuous embeddings.
    
    Creates 4 separate embeddings (one per joystick channel) that are
    concatenated to the patch sequence.
    """
    
    def __init__(
        self,
        num_bins: int = 256,
        embed_dim: int = 384,
        num_channels: int = 4,
    ):
        super().__init__()
        self.num_channels = num_channels
        self.embed_dim = embed_dim
        
        # Separate embedding for each joystick channel
        self.embeddings = nn.ModuleList([
            nn.Embedding(num_bins, embed_dim)
            for _ in range(num_channels)
        ])
        
    def forward(self, action_tokens: torch.Tensor) -> torch.Tensor:
        """
        Args:
            action_tokens: Integer tokens (B, 4)
        
        Returns:
            Action embeddings (B, 4, embed_dim)
        """
        embeddings = []
        for i, embed in enumerate(self.embeddings):
            embeddings.append(embed(action_tokens[:, i]))
        
        # Stack: list of (B, embed_dim) -> (B, 4, embed_dim)
        return torch.stack(embeddings, dim=1)


class PositionalEncoding(nn.Module):
    """Learnable positional encoding for patches + action tokens."""
    
    def __init__(
        self,
        num_patches: int,
        num_action_tokens: int,
        embed_dim: int,
    ):
        super().__init__()
        total_tokens = num_patches + num_action_tokens
        self.pos_embed = nn.Parameter(torch.zeros(1, total_tokens, embed_dim))
        
        # Initialize with truncated normal
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to input."""
        return x + self.pos_embed


if __name__ == "__main__":
    # Test layers
    batch_size = 2
    
    # Test PatchEmbedding
    print("Testing PatchEmbedding...")
    patch_embed = PatchEmbedding(img_size=(256, 144), patch_size=16, embed_dim=384)
    img = torch.randn(batch_size, 3, 144, 256)  # Note: (B, C, H, W)
    patches = patch_embed(img)
    print(f"  Input: {img.shape} -> Patches: {patches.shape}")
    print(f"  Expected: ({batch_size}, {patch_embed.num_patches}, 384)")
    
    # Test ActionEmbedding
    print("\nTesting ActionEmbedding...")
    action_embed = ActionEmbedding(num_bins=256, embed_dim=384)
    actions = torch.randint(0, 256, (batch_size, 4))
    action_embeddings = action_embed(actions)
    print(f"  Actions: {actions.shape} -> Embeddings: {action_embeddings.shape}")
    
    # Test TransformerBlock
    print("\nTesting TransformerBlock...")
    block = TransformerBlock(embed_dim=384, num_heads=6)
    x = torch.randn(batch_size, 148, 384)  # 144 patches + 4 action tokens
    out = block(x)
    print(f"  Input: {x.shape} -> Output: {out.shape}")
    
    # Test Decoder
    print("\nTesting Decoder...")
    decoder = Decoder(embed_dim=384, img_size=(256, 144), patch_size=16)
    patches_only = torch.randn(batch_size, 144, 384)  # Without action tokens
    decoded = decoder(patches_only)
    print(f"  Input: {patches_only.shape} -> Decoded: {decoded.shape}")
