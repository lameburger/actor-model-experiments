"""
Visualization script for excavator frame predictions.

Creates side-by-side comparisons, prediction videos, and action analysis plots.
"""

import os
import sys
import argparse
from pathlib import Path
from typing import List, Tuple, Optional

import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.dataset import ExcavatorDataset
from src.data.tokenizer import JoystickTokenizer
from src.evaluate import load_model_from_checkpoint


def tensor_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    """Convert tensor (C, H, W) to numpy (H, W, C) in uint8."""
    img = tensor.cpu().numpy().transpose(1, 2, 0)
    img = (img * 255).clip(0, 255).astype(np.uint8)
    return img


def create_comparison_image(
    current: torch.Tensor,
    predicted: torch.Tensor,
    target: torch.Tensor,
    action_tokens: torch.Tensor,
    tokenizer: JoystickTokenizer,
) -> np.ndarray:
    """
    Create a side-by-side comparison image.
    
    Layout: [Current Frame] [Predicted Frame] [Target Frame]
            [Action Info]   [Difference]       [Metrics]
    """
    current_np = tensor_to_numpy(current)
    predicted_np = tensor_to_numpy(predicted)
    target_np = tensor_to_numpy(target)
    
    h, w = current_np.shape[:2]
    
    # Create canvas
    canvas = np.zeros((h * 2 + 40, w * 3 + 20, 3), dtype=np.uint8)
    canvas[:] = 30  # Dark gray background
    
    # Place main images
    canvas[20:20+h, 5:5+w] = cv2.cvtColor(current_np, cv2.COLOR_RGB2BGR)
    canvas[20:20+h, 10+w:10+2*w] = cv2.cvtColor(predicted_np, cv2.COLOR_RGB2BGR)
    canvas[20:20+h, 15+2*w:15+3*w] = cv2.cvtColor(target_np, cv2.COLOR_RGB2BGR)
    
    # Add labels
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, 'Current Frame', (5, 15), font, 0.4, (255, 255, 255), 1)
    cv2.putText(canvas, 'Predicted', (10+w, 15), font, 0.4, (255, 255, 255), 1)
    cv2.putText(canvas, 'Target', (15+2*w, 15), font, 0.4, (255, 255, 255), 1)
    
    # Difference image (amplified)
    diff = np.abs(predicted_np.astype(float) - target_np.astype(float))
    diff = (diff * 3).clip(0, 255).astype(np.uint8)  # Amplify for visibility
    diff_bgr = cv2.cvtColor(diff, cv2.COLOR_RGB2BGR)
    canvas[30+h:30+2*h, 10+w:10+2*w] = diff_bgr
    cv2.putText(canvas, 'Difference (3x)', (10+w, 28+h), font, 0.4, (255, 255, 255), 1)
    
    # Action info
    action_values = tokenizer.detokenize(action_tokens).numpy()
    action_labels = ['Bucket', 'Boom', 'Cab', 'Arm']
    y_start = 35 + h
    cv2.putText(canvas, 'Actions:', (5, y_start), font, 0.4, (255, 255, 255), 1)
    for i, (label, val) in enumerate(zip(action_labels, action_values)):
        text = f'{label}: {val:+.2f}'
        cv2.putText(canvas, text, (5, y_start + 15 + i*12), font, 0.35, (200, 200, 200), 1)
    
    # Metrics
    mse = np.mean((predicted_np.astype(float) - target_np.astype(float)) ** 2)
    psnr = 10 * np.log10(255**2 / mse) if mse > 0 else float('inf')
    
    y_start = 35 + h
    cv2.putText(canvas, 'Metrics:', (15+2*w, y_start), font, 0.4, (255, 255, 255), 1)
    cv2.putText(canvas, f'MSE: {mse:.2f}', (15+2*w, y_start + 15), font, 0.35, (200, 200, 200), 1)
    cv2.putText(canvas, f'PSNR: {psnr:.1f}dB', (15+2*w, y_start + 27), font, 0.35, (200, 200, 200), 1)
    
    return canvas


def create_prediction_video(
    model: torch.nn.Module,
    dataset: ExcavatorDataset,
    device: torch.device,
    output_path: str,
    num_frames: int = 100,
    start_idx: int = 0,
    fps: int = 10,
):
    """
    Create a video showing predictions over time.
    
    Shows: Current | Predicted | Target frames side by side.
    """
    model.eval()
    tokenizer = JoystickTokenizer()
    
    # Get first frame to determine size
    current, actions, target = dataset[start_idx]
    sample_img = create_comparison_image(current, current, target, actions, tokenizer)
    h, w = sample_img.shape[:2]
    
    # Setup video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
    
    print(f"Creating prediction video: {output_path}")
    print(f"  Frames: {num_frames}, FPS: {fps}")
    
    with torch.no_grad():
        for i in range(start_idx, min(start_idx + num_frames, len(dataset))):
            current, actions, target = dataset[i]
            
            # Predict
            current_batch = current.unsqueeze(0).to(device)
            actions_batch = actions.unsqueeze(0).to(device)
            predicted = model(current_batch, actions_batch)[0].cpu()
            
            # Create comparison frame
            frame = create_comparison_image(current, predicted, target, actions, tokenizer)
            
            # Add frame number
            cv2.putText(frame, f'Frame: {i}', (frame.shape[1] - 80, 15),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            
            out.write(frame)
            
            if (i - start_idx) % 20 == 0:
                print(f"  Processed frame {i - start_idx}/{num_frames}")
    
    out.release()
    print(f"Video saved to: {output_path}")


def create_action_sweep_visualization(
    model: torch.nn.Module,
    frame: torch.Tensor,
    device: torch.device,
    output_path: str,
    action_channel: int = 1,  # Default to boom (Y of right joystick)
    num_steps: int = 9,
):
    """
    Create a visualization showing how predictions change with action values.
    
    Sweeps one action channel from -1 to +1 while keeping others neutral.
    """
    model.eval()
    tokenizer = JoystickTokenizer()
    
    channel_names = ['Bucket', 'Boom', 'Cab', 'Arm']
    channel_name = channel_names[action_channel]
    
    # Generate action values to test
    action_values = np.linspace(-1, 1, num_steps)
    
    # Get predictions for each action value
    predictions = []
    frame_batch = frame.unsqueeze(0).to(device)
    
    with torch.no_grad():
        for val in action_values:
            # Create action tokens with only one channel varying
            actions = np.zeros(4, dtype=np.float32)
            actions[action_channel] = val
            action_tokens = tokenizer.tokenize(actions).unsqueeze(0).to(device)
            
            pred = model(frame_batch, action_tokens)[0].cpu()
            predictions.append(tensor_to_numpy(pred))
    
    # Create visualization
    fig, axes = plt.subplots(2, (num_steps + 1) // 2, figsize=(15, 6))
    axes = axes.flatten()
    
    # Original frame
    original_np = tensor_to_numpy(frame)
    
    for i, (ax, pred, val) in enumerate(zip(axes, predictions, action_values)):
        ax.imshow(pred)
        ax.set_title(f'{channel_name}: {val:+.2f}', fontsize=10)
        ax.axis('off')
    
    # Hide unused axes
    for ax in axes[len(predictions):]:
        ax.axis('off')
    
    plt.suptitle(f'Action Sweep: {channel_name} Channel', fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Action sweep saved to: {output_path}")


def create_multi_action_grid(
    model: torch.nn.Module,
    frame: torch.Tensor,
    device: torch.device,
    output_path: str,
):
    """
    Create a grid showing predictions for different action combinations.
    
    Grid axes: Boom (Y) vs Bucket (X)
    """
    model.eval()
    tokenizer = JoystickTokenizer()
    
    # Generate grid of actions
    values = [-1.0, -0.5, 0.0, 0.5, 1.0]
    grid_size = len(values)
    
    frame_batch = frame.unsqueeze(0).to(device)
    frame_np = tensor_to_numpy(frame)
    h, w = frame_np.shape[:2]
    
    # Create output canvas
    canvas = np.zeros((h * grid_size + 60, w * grid_size + 60, 3), dtype=np.uint8)
    canvas[:] = 30
    
    with torch.no_grad():
        for i, boom_val in enumerate(values):
            for j, bucket_val in enumerate(values):
                # Create action tokens
                actions = np.array([bucket_val, boom_val, 0.0, 0.0], dtype=np.float32)
                action_tokens = tokenizer.tokenize(actions).unsqueeze(0).to(device)
                
                # Predict
                pred = model(frame_batch, action_tokens)[0].cpu()
                pred_np = tensor_to_numpy(pred)
                
                # Place in grid
                y = 40 + i * h
                x = 40 + j * w
                canvas[y:y+h, x:x+w] = cv2.cvtColor(pred_np, cv2.COLOR_RGB2BGR)
    
    # Add labels
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, 'Bucket (X)', (canvas.shape[1]//2 - 30, 20), font, 0.5, (255, 255, 255), 1)
    
    for j, val in enumerate(values):
        x = 40 + j * w + w // 2 - 15
        cv2.putText(canvas, f'{val:+.1f}', (x, 35), font, 0.4, (200, 200, 200), 1)
    
    for i, val in enumerate(values):
        y = 40 + i * h + h // 2
        cv2.putText(canvas, f'{val:+.1f}', (5, y), font, 0.4, (200, 200, 200), 1)
    
    # Rotated Y-axis label (approximate with multiple characters)
    cv2.putText(canvas, 'B', (15, canvas.shape[0]//2 - 20), font, 0.4, (255, 255, 255), 1)
    cv2.putText(canvas, 'o', (15, canvas.shape[0]//2 - 8), font, 0.4, (255, 255, 255), 1)
    cv2.putText(canvas, 'o', (15, canvas.shape[0]//2 + 4), font, 0.4, (255, 255, 255), 1)
    cv2.putText(canvas, 'm', (13, canvas.shape[0]//2 + 16), font, 0.4, (255, 255, 255), 1)
    
    cv2.imwrite(output_path, canvas)
    print(f"Action grid saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Visualize excavator frame predictions')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--output-dir', type=str, default='visualizations', help='Output directory')
    parser.add_argument('--video', action='store_true', help='Create prediction video')
    parser.add_argument('--video-frames', type=int, default=100, help='Number of frames for video')
    parser.add_argument('--action-sweep', action='store_true', help='Create action sweep visualization')
    parser.add_argument('--action-grid', action='store_true', help='Create action grid visualization')
    parser.add_argument('--samples', type=int, default=10, help='Number of sample comparisons')
    args = parser.parse_args()
    
    # Setup
    os.makedirs(args.output_dir, exist_ok=True)
    
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    print(f"Using device: {device}")
    
    # Load model
    print(f"\nLoading model from {args.checkpoint}")
    model, config = load_model_from_checkpoint(args.checkpoint, device)
    
    # Load dataset
    print("Loading dataset...")
    dataset = ExcavatorDataset(
        data_dir=config['data']['data_dir'],
        future_offset=config['data']['future_offset'],
        frame_size=tuple(config['data']['frame_size']),
        bins=config['data']['num_bins'],
    )
    
    tokenizer = JoystickTokenizer()
    
    # Create sample comparisons
    print(f"\nCreating {args.samples} sample comparisons...")
    model.eval()
    
    for i in range(min(args.samples, len(dataset))):
        idx = i * (len(dataset) // args.samples)
        current, actions, target = dataset[idx]
        
        with torch.no_grad():
            current_batch = current.unsqueeze(0).to(device)
            actions_batch = actions.unsqueeze(0).to(device)
            predicted = model(current_batch, actions_batch)[0].cpu()
        
        comparison = create_comparison_image(current, predicted, target, actions, tokenizer)
        output_path = os.path.join(args.output_dir, f'sample_{i:03d}.png')
        cv2.imwrite(output_path, comparison)
    
    print(f"Saved sample comparisons to {args.output_dir}")
    
    # Create video if requested
    if args.video:
        video_path = os.path.join(args.output_dir, 'predictions.mp4')
        create_prediction_video(
            model, dataset, device, video_path,
            num_frames=args.video_frames
        )
    
    # Create action sweep if requested
    if args.action_sweep:
        sample_frame, _, _ = dataset[len(dataset) // 2]
        for channel in range(4):
            channel_names = ['bucket', 'boom', 'cab', 'arm']
            output_path = os.path.join(args.output_dir, f'action_sweep_{channel_names[channel]}.png')
            create_action_sweep_visualization(
                model, sample_frame, device, output_path,
                action_channel=channel
            )
    
    # Create action grid if requested
    if args.action_grid:
        sample_frame, _, _ = dataset[len(dataset) // 2]
        output_path = os.path.join(args.output_dir, 'action_grid.png')
        create_multi_action_grid(model, sample_frame, device, output_path)
    
    print("\nVisualization complete!")


if __name__ == "__main__":
    main()
