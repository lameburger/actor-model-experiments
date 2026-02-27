"""
Joystick value tokenization for the excavator frame prediction model.

Maps continuous joystick values in [-1.0, 1.0] to discrete tokens in [0, 255].
This discretization helps the model learn action-conditioned predictions more effectively.
"""

import numpy as np
import torch
from typing import Union, List


def tokenize_joystick(value: float, bins: int = 256) -> int:
    """
    Convert a continuous joystick value to a discrete token.
    
    Args:
        value: Joystick value in range [-1.0, 1.0]
        bins: Number of discrete bins (default 256)
    
    Returns:
        Integer token in range [0, bins-1]
    """
    # Clamp to valid range
    value = max(-1.0, min(1.0, value))
    
    # Map [-1, 1] to [0, bins-1]
    # -1.0 -> 0, 0.0 -> 127/128, 1.0 -> 255
    normalized = (value + 1.0) / 2.0  # [0, 1]
    token = int(normalized * (bins - 1))
    
    return max(0, min(bins - 1, token))


def detokenize_joystick(token: int, bins: int = 256) -> float:
    """
    Convert a discrete token back to a continuous joystick value.
    
    Args:
        token: Integer token in range [0, bins-1]
        bins: Number of discrete bins (default 256)
    
    Returns:
        Joystick value in range [-1.0, 1.0]
    """
    # Map [0, bins-1] to [-1, 1]
    normalized = token / (bins - 1)  # [0, 1]
    value = normalized * 2.0 - 1.0   # [-1, 1]
    
    return value


class JoystickTokenizer:
    """
    Tokenizer class for batch processing of joystick values.
    
    Handles the 4-channel joystick input:
    - Channel 0: Right joystick X (Bucket control)
    - Channel 1: Right joystick Y (Boom control)
    - Channel 2: Left joystick X (Cab rotation)
    - Channel 3: Left joystick Y (Arm control)
    """
    
    def __init__(self, bins: int = 256):
        self.bins = bins
        self.num_channels = 4
        
    def tokenize(self, values: Union[List[float], np.ndarray, torch.Tensor]) -> torch.Tensor:
        """
        Tokenize a batch of joystick values.
        
        Args:
            values: Array of shape (4,) or (batch, 4) with joystick values
        
        Returns:
            Tensor of shape (4,) or (batch, 4) with integer tokens
        """
        if isinstance(values, torch.Tensor):
            values = values.numpy()
        
        values = np.asarray(values)
        
        # Handle single sample vs batch
        if values.ndim == 1:
            values = values.reshape(1, -1)
            squeeze = True
        else:
            squeeze = False
            
        # Clamp and normalize
        values = np.clip(values, -1.0, 1.0)
        normalized = (values + 1.0) / 2.0
        tokens = (normalized * (self.bins - 1)).astype(np.int64)
        tokens = np.clip(tokens, 0, self.bins - 1)
        
        result = torch.from_numpy(tokens)
        
        if squeeze:
            result = result.squeeze(0)
            
        return result
    
    def detokenize(self, tokens: Union[List[int], np.ndarray, torch.Tensor]) -> torch.Tensor:
        """
        Convert tokens back to continuous joystick values.
        
        Args:
            tokens: Array of shape (4,) or (batch, 4) with integer tokens
        
        Returns:
            Tensor of shape (4,) or (batch, 4) with joystick values in [-1, 1]
        """
        if isinstance(tokens, torch.Tensor):
            tokens = tokens.numpy()
            
        tokens = np.asarray(tokens)
        
        # Handle single sample vs batch
        if tokens.ndim == 1:
            tokens = tokens.reshape(1, -1)
            squeeze = True
        else:
            squeeze = False
            
        normalized = tokens / (self.bins - 1)
        values = normalized * 2.0 - 1.0
        
        result = torch.from_numpy(values).float()
        
        if squeeze:
            result = result.squeeze(0)
            
        return result
    
    def get_neutral_tokens(self) -> torch.Tensor:
        """Get tokens representing neutral joystick position (0, 0, 0, 0)."""
        neutral = self.bins // 2  # 128 for 256 bins
        return torch.tensor([neutral] * self.num_channels, dtype=torch.long)
    
    def get_extreme_tokens(self, direction: str) -> torch.Tensor:
        """
        Get tokens for extreme joystick positions.
        
        Args:
            direction: One of 'boom_up', 'boom_down', 'bucket_open', 'bucket_close',
                      'cab_left', 'cab_right', 'arm_extend', 'arm_retract'
        
        Returns:
            Tensor of shape (4,) with action tokens
        """
        tokens = self.get_neutral_tokens().clone()
        
        direction_map = {
            # Right joystick (marker 0)
            'bucket_close': (0, 0),      # X negative
            'bucket_open': (0, self.bins - 1),   # X positive
            'boom_down': (1, 0),         # Y negative
            'boom_up': (1, self.bins - 1),      # Y positive
            # Left joystick (marker 1)
            'cab_left': (2, 0),          # X negative
            'cab_right': (2, self.bins - 1),    # X positive
            'arm_retract': (3, 0),       # Y negative
            'arm_extend': (3, self.bins - 1),   # Y positive
        }
        
        if direction in direction_map:
            channel, value = direction_map[direction]
            tokens[channel] = value
            
        return tokens


if __name__ == "__main__":
    # Test the tokenizer
    tokenizer = JoystickTokenizer(bins=256)
    
    # Test single value
    print("Single value tests:")
    for val in [-1.0, -0.5, 0.0, 0.5, 1.0]:
        token = tokenize_joystick(val)
        recovered = detokenize_joystick(token)
        print(f"  {val:+.2f} -> token {token:3d} -> {recovered:+.4f}")
    
    # Test batch
    print("\nBatch tokenization:")
    values = np.array([[-0.5, 0.0, 0.5, 1.0], [0.0, 0.0, 0.0, 0.0]])
    tokens = tokenizer.tokenize(values)
    recovered = tokenizer.detokenize(tokens)
    print(f"  Input: {values}")
    print(f"  Tokens: {tokens}")
    print(f"  Recovered: {recovered}")
    
    # Test extreme positions
    print("\nExtreme positions:")
    for direction in ['boom_up', 'boom_down', 'bucket_open', 'arm_extend']:
        tokens = tokenizer.get_extreme_tokens(direction)
        values = tokenizer.detokenize(tokens)
        print(f"  {direction}: tokens={tokens.tolist()}, values={values.tolist()}")
