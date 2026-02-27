"""
PyTorch Dataset for excavator frame prediction.

Loads video frames and synchronized joystick data, creating training pairs
of (current_frame, action_tokens, future_frame).
"""

import os
import glob
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Tuple, List, Optional, Dict
import cv2
from datetime import datetime

from .tokenizer import JoystickTokenizer


class ExcavatorDataset(Dataset):
    """
    Dataset for excavator frame prediction training.
    
    Each sample contains:
    - current_frame: RGB image at time t (C, H, W)
    - action_tokens: Tokenized joystick values at time t (4,)
    - future_frame: RGB image at time t + future_offset (C, H, W)
    """
    
    def __init__(
        self,
        data_dir: str,
        future_offset: int = 10,
        frame_size: Tuple[int, int] = (256, 144),
        bins: int = 256,
        sessions: Optional[List[str]] = None,
        transform=None,
    ):
        """
        Args:
            data_dir: Path to excavator_data directory
            future_offset: Number of frames into the future to predict (default 10 = 400ms)
            frame_size: Target frame size (width, height)
            bins: Number of bins for joystick tokenization
            sessions: List of session folder names to include (None = all)
            transform: Optional torchvision transforms to apply
        """
        self.data_dir = data_dir
        self.future_offset = future_offset
        self.frame_size = frame_size
        self.tokenizer = JoystickTokenizer(bins=bins)
        self.transform = transform
        
        # Find all sessions
        if sessions is None:
            session_dirs = sorted(glob.glob(os.path.join(data_dir, "*")))
            sessions = [os.path.basename(d) for d in session_dirs if os.path.isdir(d)]
        
        self.sessions = sessions
        
        # Build index of all valid samples
        self.samples: List[Dict] = []
        self._build_index()
        
    def _build_index(self):
        """Build an index of all valid (frame, action, future_frame) samples."""
        print(f"Building dataset index from {len(self.sessions)} sessions...")
        
        for session in self.sessions:
            session_path = os.path.join(self.data_dir, session)
            
            # Find video and CSV files
            video_path = os.path.join(session_path, f"D01_{session}.mp4")
            csv_path = os.path.join(session_path, f"D05_{session}.csv")
            
            if not os.path.exists(video_path) or not os.path.exists(csv_path):
                print(f"  Skipping {session}: missing files")
                continue
            
            # Get video info
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                print(f"  Skipping {session}: cannot open video")
                continue
                
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            cap.release()
            
            # Load joystick data
            try:
                joystick_df = pd.read_csv(csv_path)
            except Exception as e:
                print(f"  Skipping {session}: cannot read CSV - {e}")
                continue
            
            # Parse joystick data into per-frame format
            # CSV has 2 rows per timestamp (marker 0 and marker 1)
            joystick_data = self._parse_joystick_csv(joystick_df)
            
            # Create samples for valid frame indices
            # We need current frame + future_offset to exist
            num_valid = min(total_frames - self.future_offset, len(joystick_data))
            
            for frame_idx in range(num_valid):
                self.samples.append({
                    'session': session,
                    'video_path': video_path,
                    'frame_idx': frame_idx,
                    'joystick': joystick_data[frame_idx],
                })
            
            print(f"  {session}: {num_valid} samples (video: {total_frames} frames, joystick: {len(joystick_data)} entries)")
        
        print(f"Total samples: {len(self.samples)}")
    
    def _parse_joystick_csv(self, df: pd.DataFrame) -> List[np.ndarray]:
        """
        Parse joystick CSV into list of 4-channel arrays per frame.
        
        Returns:
            List of arrays, each shape (4,) containing [right_x, right_y, left_x, left_y]
        """
        # Group by timestamp
        timestamps = df['timestamp'].unique()
        
        joystick_data = []
        for ts in sorted(timestamps):
            ts_data = df[df['timestamp'] == ts]
            
            # Initialize with zeros
            values = np.zeros(4, dtype=np.float32)
            
            for _, row in ts_data.iterrows():
                marker_id = int(row['marker_id'])
                if marker_id == 0:  # Right joystick
                    values[0] = row['normalized_x']  # Bucket
                    values[1] = row['normalized_y']  # Boom
                elif marker_id == 1:  # Left joystick
                    values[2] = row['normalized_x']  # Cab
                    values[3] = row['normalized_y']  # Arm
            
            joystick_data.append(values)
        
        return joystick_data
    
    def _load_frame(self, video_path: str, frame_idx: int) -> np.ndarray:
        """Load a single frame from video and resize."""
        cap = cv2.VideoCapture(video_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        cap.release()
        
        if not ret:
            raise RuntimeError(f"Failed to read frame {frame_idx} from {video_path}")
        
        # Convert BGR to RGB
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Resize to target size
        frame = cv2.resize(frame, self.frame_size, interpolation=cv2.INTER_AREA)
        
        return frame
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Get a training sample.
        
        Returns:
            current_frame: Tensor of shape (3, H, W) normalized to [0, 1]
            action_tokens: Tensor of shape (4,) with integer tokens
            future_frame: Tensor of shape (3, H, W) normalized to [0, 1]
        """
        sample = self.samples[idx]
        
        # Load current and future frames
        current_frame = self._load_frame(sample['video_path'], sample['frame_idx'])
        future_frame = self._load_frame(sample['video_path'], sample['frame_idx'] + self.future_offset)
        
        # Convert to tensors and normalize to [0, 1]
        current_frame = torch.from_numpy(current_frame).permute(2, 0, 1).float() / 255.0
        future_frame = torch.from_numpy(future_frame).permute(2, 0, 1).float() / 255.0
        
        # Tokenize joystick values
        action_tokens = self.tokenizer.tokenize(sample['joystick'])
        
        # Apply transforms if provided
        if self.transform:
            current_frame = self.transform(current_frame)
            future_frame = self.transform(future_frame)
        
        return current_frame, action_tokens, future_frame
    
    def get_session_samples(self, session: str) -> List[int]:
        """Get indices of all samples from a specific session."""
        return [i for i, s in enumerate(self.samples) if s['session'] == session]


class ExcavatorDatasetCached(ExcavatorDataset):
    """
    Cached version of ExcavatorDataset that preloads all frames into memory.
    
    Faster training but requires more RAM. Recommended for small datasets.
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._frame_cache: Dict[Tuple[str, int], np.ndarray] = {}
        self._preload_frames()
    
    def _preload_frames(self):
        """Preload all required frames into memory."""
        print("Preloading frames into memory...")
        
        # Collect all unique (video_path, frame_idx) pairs we need
        frames_to_load = set()
        for sample in self.samples:
            frames_to_load.add((sample['video_path'], sample['frame_idx']))
            frames_to_load.add((sample['video_path'], sample['frame_idx'] + self.future_offset))
        
        # Load frames
        current_video = None
        cap = None
        
        for video_path, frame_idx in sorted(frames_to_load):
            if video_path != current_video:
                if cap is not None:
                    cap.release()
                cap = cv2.VideoCapture(video_path)
                current_video = video_path
            
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            
            if ret:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame = cv2.resize(frame, self.frame_size, interpolation=cv2.INTER_AREA)
                self._frame_cache[(video_path, frame_idx)] = frame
        
        if cap is not None:
            cap.release()
        
        print(f"Cached {len(self._frame_cache)} frames")
    
    def _load_frame(self, video_path: str, frame_idx: int) -> np.ndarray:
        """Load frame from cache."""
        key = (video_path, frame_idx)
        if key in self._frame_cache:
            return self._frame_cache[key]
        else:
            # Fallback to loading from video
            return super()._load_frame(video_path, frame_idx)


def create_train_val_split(
    dataset: ExcavatorDataset,
    val_ratio: float = 0.2,
    by_session: bool = True,
) -> Tuple[List[int], List[int]]:
    """
    Create train/validation split indices.
    
    Args:
        dataset: ExcavatorDataset instance
        val_ratio: Fraction of data for validation
        by_session: If True, split by session (recommended to avoid data leakage)
    
    Returns:
        train_indices, val_indices
    """
    if by_session:
        # Split by session to avoid temporal leakage
        sessions = list(set(s['session'] for s in dataset.samples))
        np.random.shuffle(sessions)
        
        n_val = max(1, int(len(sessions) * val_ratio))
        val_sessions = set(sessions[:n_val])
        
        train_indices = [i for i, s in enumerate(dataset.samples) if s['session'] not in val_sessions]
        val_indices = [i for i, s in enumerate(dataset.samples) if s['session'] in val_sessions]
    else:
        # Random split
        indices = list(range(len(dataset)))
        np.random.shuffle(indices)
        
        n_val = int(len(indices) * val_ratio)
        val_indices = indices[:n_val]
        train_indices = indices[n_val:]
    
    return train_indices, val_indices


if __name__ == "__main__":
    # Test the dataset
    import sys
    
    data_dir = "excavator_data"
    if len(sys.argv) > 1:
        data_dir = sys.argv[1]
    
    print(f"Loading dataset from {data_dir}")
    dataset = ExcavatorDataset(data_dir, future_offset=10)
    
    print(f"\nDataset size: {len(dataset)}")
    
    if len(dataset) > 0:
        # Get a sample
        current, actions, future = dataset[0]
        print(f"\nSample shapes:")
        print(f"  Current frame: {current.shape}")
        print(f"  Action tokens: {actions.shape}, values: {actions.tolist()}")
        print(f"  Future frame: {future.shape}")
        
        # Test train/val split
        train_idx, val_idx = create_train_val_split(dataset, val_ratio=0.2)
        print(f"\nTrain/Val split:")
        print(f"  Train samples: {len(train_idx)}")
        print(f"  Val samples: {len(val_idx)}")
