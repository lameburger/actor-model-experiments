"""
Evaluation script for the excavator frame prediction model.

Includes:
- Standard metrics (MSE, SSIM, PSNR)
- The "Stall Test" to verify physical understanding
"""

import os
import sys
import yaml
import argparse
from pathlib import Path
from typing import Tuple, Dict, List

import torch
import torch.nn as nn
import numpy as np
import cv2
from torch.utils.data import DataLoader, Subset

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.dataset import ExcavatorDataset, create_train_val_split
from src.data.tokenizer import JoystickTokenizer
from src.models.vit_predictor import create_small_vit_predictor, create_tiny_vit_predictor


def calculate_psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Calculate Peak Signal-to-Noise Ratio."""
    mse = torch.mean((pred - target) ** 2).item()
    if mse == 0:
        return float('inf')
    return 10 * np.log10(1.0 / mse)


def calculate_ssim(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11) -> float:
    """
    Calculate Structural Similarity Index (simplified version).
    
    For a more accurate implementation, consider using pytorch_msssim or skimage.
    """
    # Constants for stability
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    
    # Convert to numpy for easier processing
    pred_np = pred.cpu().numpy()
    target_np = target.cpu().numpy()
    
    # Calculate means
    mu_pred = np.mean(pred_np)
    mu_target = np.mean(target_np)
    
    # Calculate variances and covariance
    sigma_pred = np.var(pred_np)
    sigma_target = np.var(target_np)
    sigma_both = np.mean((pred_np - mu_pred) * (target_np - mu_target))
    
    # SSIM formula
    numerator = (2 * mu_pred * mu_target + C1) * (2 * sigma_both + C2)
    denominator = (mu_pred ** 2 + mu_target ** 2 + C1) * (sigma_pred + sigma_target + C2)
    
    return numerator / denominator


def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """
    Evaluate model on a dataset.
    
    Returns:
        Dictionary with metrics: mse, psnr, ssim
    """
    model.eval()
    
    total_mse = 0
    total_psnr = 0
    total_ssim = 0
    num_samples = 0
    
    with torch.no_grad():
        for current_frame, action_tokens, future_frame in dataloader:
            current_frame = current_frame.to(device)
            action_tokens = action_tokens.to(device)
            future_frame = future_frame.to(device)
            
            predicted_frame = model(current_frame, action_tokens)
            
            # Calculate metrics for each sample in batch
            batch_size = current_frame.size(0)
            for i in range(batch_size):
                pred = predicted_frame[i]
                target = future_frame[i]
                
                mse = torch.mean((pred - target) ** 2).item()
                psnr = calculate_psnr(pred, target)
                ssim = calculate_ssim(pred, target)
                
                total_mse += mse
                total_psnr += psnr
                total_ssim += ssim
                num_samples += 1
    
    return {
        'mse': total_mse / num_samples,
        'psnr': total_psnr / num_samples,
        'ssim': total_ssim / num_samples,
    }


class StallTest:
    """
    The "Stall Test" validates that the model understands physical constraints.
    
    When the bucket is touching the ground and we command "boom down",
    the model should predict minimal movement (the arm can't go lower).
    """
    
    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        tokenizer: JoystickTokenizer,
    ):
        self.model = model
        self.device = device
        self.tokenizer = tokenizer
        
    def run_stall_test(
        self,
        frame: torch.Tensor,
        save_dir: str = None,
    ) -> Dict[str, float]:
        """
        Run the stall test on a single frame.
        
        Args:
            frame: Input frame (C, H, W) or (1, C, H, W) - should show bucket near ground
            save_dir: Optional directory to save visualizations
        
        Returns:
            Dictionary with analysis results
        """
        self.model.eval()
        
        # Ensure batch dimension
        if frame.dim() == 3:
            frame = frame.unsqueeze(0)
        frame = frame.to(self.device)
        
        # Get different action tokens
        neutral_tokens = self.tokenizer.get_neutral_tokens().unsqueeze(0).to(self.device)
        boom_down_tokens = self.tokenizer.get_extreme_tokens('boom_down').unsqueeze(0).to(self.device)
        boom_up_tokens = self.tokenizer.get_extreme_tokens('boom_up').unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            # Predict with different actions
            pred_neutral = self.model(frame, neutral_tokens)
            pred_boom_down = self.model(frame, boom_down_tokens)
            pred_boom_up = self.model(frame, boom_up_tokens)
        
        # Calculate pixel differences
        diff_neutral = torch.mean(torch.abs(pred_neutral - frame)).item()
        diff_boom_down = torch.mean(torch.abs(pred_boom_down - frame)).item()
        diff_boom_up = torch.mean(torch.abs(pred_boom_up - frame)).item()
        
        # The key insight: if bucket is at ground, boom_down should cause
        # less change than boom_up (physically can't go lower)
        stall_ratio = diff_boom_down / (diff_boom_up + 1e-6)
        
        results = {
            'diff_neutral': diff_neutral,
            'diff_boom_down': diff_boom_down,
            'diff_boom_up': diff_boom_up,
            'stall_ratio': stall_ratio,
            'stall_detected': stall_ratio < 0.5,  # Down causes less than half the change of up
        }
        
        # Save visualizations if requested
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            self._save_comparison(
                frame[0], pred_neutral[0], pred_boom_down[0], pred_boom_up[0],
                save_dir
            )
        
        return results
    
    def _save_comparison(
        self,
        original: torch.Tensor,
        pred_neutral: torch.Tensor,
        pred_down: torch.Tensor,
        pred_up: torch.Tensor,
        save_dir: str,
    ):
        """Save comparison images."""
        def tensor_to_image(t):
            img = t.cpu().numpy().transpose(1, 2, 0)
            img = (img * 255).clip(0, 255).astype(np.uint8)
            return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        
        cv2.imwrite(os.path.join(save_dir, 'original.png'), tensor_to_image(original))
        cv2.imwrite(os.path.join(save_dir, 'pred_neutral.png'), tensor_to_image(pred_neutral))
        cv2.imwrite(os.path.join(save_dir, 'pred_boom_down.png'), tensor_to_image(pred_down))
        cv2.imwrite(os.path.join(save_dir, 'pred_boom_up.png'), tensor_to_image(pred_up))
        
        # Create difference images (amplified for visibility)
        diff_down = torch.abs(pred_down - original) * 5
        diff_up = torch.abs(pred_up - original) * 5
        
        cv2.imwrite(os.path.join(save_dir, 'diff_boom_down.png'), tensor_to_image(diff_down))
        cv2.imwrite(os.path.join(save_dir, 'diff_boom_up.png'), tensor_to_image(diff_up))
        
        # Create side-by-side comparison
        original_img = tensor_to_image(original)
        down_img = tensor_to_image(pred_down)
        up_img = tensor_to_image(pred_up)
        
        h, w = original_img.shape[:2]
        comparison = np.zeros((h, w * 3, 3), dtype=np.uint8)
        comparison[:, :w] = original_img
        comparison[:, w:2*w] = down_img
        comparison[:, 2*w:] = up_img
        
        # Add labels
        cv2.putText(comparison, 'Original', (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(comparison, 'Boom Down', (w + 10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(comparison, 'Boom Up', (2*w + 10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cv2.imwrite(os.path.join(save_dir, 'stall_test_comparison.png'), comparison)
        print(f"Saved stall test visualizations to {save_dir}")


def run_comprehensive_evaluation(
    model: nn.Module,
    dataset: ExcavatorDataset,
    device: torch.device,
    output_dir: str = "evaluation_results",
    num_stall_samples: int = 5,
) -> Dict:
    """
    Run comprehensive evaluation including metrics and stall tests.
    
    Args:
        model: Trained model
        dataset: Test dataset
        device: Torch device
        output_dir: Directory to save results
        num_stall_samples: Number of samples for stall test
    
    Returns:
        Dictionary with all evaluation results
    """
    os.makedirs(output_dir, exist_ok=True)
    
    results = {}
    
    # Standard metrics on full dataset
    print("Calculating standard metrics...")
    dataloader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=2)
    metrics = evaluate_model(model, dataloader, device)
    results['metrics'] = metrics
    print(f"  MSE: {metrics['mse']:.6f}")
    print(f"  PSNR: {metrics['psnr']:.2f} dB")
    print(f"  SSIM: {metrics['ssim']:.4f}")
    
    # Stall tests
    print("\nRunning stall tests...")
    tokenizer = JoystickTokenizer()
    stall_test = StallTest(model, device, tokenizer)
    
    stall_results = []
    for i in range(min(num_stall_samples, len(dataset))):
        # Get a sample frame
        current_frame, _, _ = dataset[i * (len(dataset) // num_stall_samples)]
        
        # Run stall test
        save_dir = os.path.join(output_dir, f'stall_test_{i}')
        result = stall_test.run_stall_test(current_frame, save_dir)
        stall_results.append(result)
        
        print(f"  Sample {i}: stall_ratio={result['stall_ratio']:.4f}, detected={result['stall_detected']}")
    
    results['stall_tests'] = stall_results
    
    # Summary
    stall_detected_count = sum(1 for r in stall_results if r['stall_detected'])
    results['summary'] = {
        'total_samples': len(dataset),
        'stall_test_samples': len(stall_results),
        'stall_detected_count': stall_detected_count,
        'stall_detection_rate': stall_detected_count / len(stall_results) if stall_results else 0,
    }
    
    # Save results
    import json
    with open(os.path.join(output_dir, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    
    return results


def load_model_from_checkpoint(
    checkpoint_path: str,
    device: torch.device,
) -> nn.Module:
    """Load a trained model from checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint['config']
    
    # Create model
    model_type = config['model'].get('type', 'small')
    model_config = {
        'img_size': tuple(config['model']['img_size']),
        'patch_size': config['model']['patch_size'],
        'embed_dim': config['model']['embed_dim'],
        'depth': config['model']['depth'],
        'num_heads': config['model']['num_heads'],
        'mlp_ratio': config['model']['mlp_ratio'],
        'dropout': 0.0,  # No dropout during evaluation
        'num_action_bins': config['data']['num_bins'],
    }
    
    if model_type == 'tiny':
        model = create_tiny_vit_predictor(**model_config)
    else:
        model = create_small_vit_predictor(**model_config)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    return model, config


def main():
    parser = argparse.ArgumentParser(description='Evaluate excavator frame predictor')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--config', type=str, default='config.yaml', help='Path to config file')
    parser.add_argument('--output-dir', type=str, default='evaluation_results', help='Output directory')
    parser.add_argument('--stall-samples', type=int, default=5, help='Number of stall test samples')
    args = parser.parse_args()
    
    # Setup device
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
    print(f"Model loaded with {model.get_num_params():,} parameters")
    
    # Load dataset
    print("\nLoading dataset...")
    dataset = ExcavatorDataset(
        data_dir=config['data']['data_dir'],
        future_offset=config['data']['future_offset'],
        frame_size=tuple(config['data']['frame_size']),
        bins=config['data']['num_bins'],
    )
    
    # Use validation split for evaluation
    _, val_indices = create_train_val_split(dataset, val_ratio=config['data']['val_ratio'])
    val_dataset = Subset(dataset, val_indices)
    print(f"Evaluation samples: {len(val_dataset)}")
    
    # Run evaluation
    print("\nRunning evaluation...")
    results = run_comprehensive_evaluation(
        model=model,
        dataset=val_dataset,
        device=device,
        output_dir=args.output_dir,
        num_stall_samples=args.stall_samples,
    )
    
    # Print summary
    print("\n" + "="*50)
    print("EVALUATION SUMMARY")
    print("="*50)
    print(f"MSE: {results['metrics']['mse']:.6f}")
    print(f"PSNR: {results['metrics']['psnr']:.2f} dB")
    print(f"SSIM: {results['metrics']['ssim']:.4f}")
    print(f"Stall Detection Rate: {results['summary']['stall_detection_rate']:.1%}")
    print(f"\nResults saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
