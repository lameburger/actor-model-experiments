"""
Training script for the excavator frame prediction model.
"""

import os
import sys
import yaml
import argparse
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
import torchvision.utils as vutils

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.dataset import ExcavatorDataset, ExcavatorDatasetCached, create_train_val_split
from src.models.vit_predictor import create_small_vit_predictor, create_tiny_vit_predictor


def get_device(config_device: str) -> torch.device:
    """Get the appropriate device for training."""
    if config_device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif torch.backends.mps.is_available():
            return torch.device("mps")
        else:
            return torch.device("cpu")
    return torch.device(config_device)


def create_model(config: dict, device: torch.device) -> nn.Module:
    """Create model based on config."""
    model_type = config['model'].get('type', 'small')
    
    model_config = {
        'img_size': tuple(config['model']['img_size']),
        'patch_size': config['model']['patch_size'],
        'embed_dim': config['model']['embed_dim'],
        'depth': config['model']['depth'],
        'num_heads': config['model']['num_heads'],
        'mlp_ratio': config['model']['mlp_ratio'],
        'dropout': config['model']['dropout'],
        'num_action_bins': config['data']['num_bins'],
    }
    
    if model_type == 'tiny':
        model = create_tiny_vit_predictor(**model_config)
    else:
        model = create_small_vit_predictor(**model_config)
    
    return model.to(device)


def create_optimizer(model: nn.Module, config: dict) -> optim.Optimizer:
    """Create optimizer."""
    return optim.AdamW(
        model.parameters(),
        lr=config['training']['learning_rate'],
        weight_decay=config['training']['weight_decay'],
    )


def create_scheduler(optimizer: optim.Optimizer, config: dict, steps_per_epoch: int):
    """Create learning rate scheduler."""
    total_steps = config['training']['epochs'] * steps_per_epoch
    warmup_steps = config['training']['warmup_epochs'] * steps_per_epoch
    
    if config['training']['lr_scheduler'] == 'cosine':
        # Cosine annealing with warmup
        def lr_lambda(step):
            if step < warmup_steps:
                return step / warmup_steps
            else:
                progress = (step - warmup_steps) / (total_steps - warmup_steps)
                min_lr_ratio = config['training']['min_lr'] / config['training']['learning_rate']
                return min_lr_ratio + (1 - min_lr_ratio) * 0.5 * (1 + torch.cos(torch.tensor(progress * 3.14159)).item())
        
        return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    else:
        # Step scheduler
        return optim.lr_scheduler.StepLR(optimizer, step_size=10 * steps_per_epoch, gamma=0.5)


def create_loss_fn(config: dict) -> nn.Module:
    """Create loss function."""
    loss_type = config['training'].get('loss', 'mse')
    
    if loss_type == 'l1':
        return nn.L1Loss()
    elif loss_type == 'mse':
        return nn.MSELoss()
    else:
        return nn.MSELoss()


def train_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: optim.Optimizer,
    scheduler,
    loss_fn: nn.Module,
    device: torch.device,
    epoch: int,
    writer: SummaryWriter,
    config: dict,
    global_step: int,
) -> tuple:
    """Train for one epoch."""
    model.train()
    total_loss = 0
    num_batches = 0
    
    for batch_idx, (current_frame, action_tokens, future_frame) in enumerate(train_loader):
        # Move to device
        current_frame = current_frame.to(device)
        action_tokens = action_tokens.to(device)
        future_frame = future_frame.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        predicted_frame = model(current_frame, action_tokens)
        
        # Compute loss
        loss = loss_fn(predicted_frame, future_frame)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        scheduler.step()
        
        # Logging
        total_loss += loss.item()
        num_batches += 1
        global_step += 1
        
        # Log to tensorboard
        if global_step % config['logging']['log_every'] == 0:
            writer.add_scalar('train/loss', loss.item(), global_step)
            writer.add_scalar('train/lr', scheduler.get_last_lr()[0], global_step)
        
        # Log sample predictions
        if global_step % config['logging']['sample_every'] == 0:
            with torch.no_grad():
                # Create comparison grid: input, predicted, target
                n_samples = min(4, current_frame.size(0))
                comparison = torch.cat([
                    current_frame[:n_samples],
                    predicted_frame[:n_samples],
                    future_frame[:n_samples],
                ], dim=0)
                grid = vutils.make_grid(comparison, nrow=n_samples, normalize=True)
                writer.add_image('train/samples', grid, global_step)
        
        # Print progress
        if batch_idx % 10 == 0:
            print(f"  Batch {batch_idx}/{len(train_loader)}, Loss: {loss.item():.6f}, LR: {scheduler.get_last_lr()[0]:.6f}")
    
    avg_loss = total_loss / num_batches
    return avg_loss, global_step


def validate(
    model: nn.Module,
    val_loader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
    epoch: int,
    writer: SummaryWriter,
) -> float:
    """Validate the model."""
    model.eval()
    total_loss = 0
    num_batches = 0
    
    with torch.no_grad():
        for current_frame, action_tokens, future_frame in val_loader:
            current_frame = current_frame.to(device)
            action_tokens = action_tokens.to(device)
            future_frame = future_frame.to(device)
            
            predicted_frame = model(current_frame, action_tokens)
            loss = loss_fn(predicted_frame, future_frame)
            
            total_loss += loss.item()
            num_batches += 1
    
    avg_loss = total_loss / num_batches
    writer.add_scalar('val/loss', avg_loss, epoch)
    
    # Log validation samples
    with torch.no_grad():
        current_frame = current_frame[:4]
        action_tokens = action_tokens[:4]
        future_frame = future_frame[:4]
        predicted_frame = model(current_frame, action_tokens)
        
        comparison = torch.cat([current_frame, predicted_frame, future_frame], dim=0)
        grid = vutils.make_grid(comparison, nrow=4, normalize=True)
        writer.add_image('val/samples', grid, epoch)
    
    return avg_loss


def save_checkpoint(
    model: nn.Module,
    optimizer: optim.Optimizer,
    scheduler,
    epoch: int,
    global_step: int,
    val_loss: float,
    config: dict,
    checkpoint_dir: str,
    is_best: bool = False,
):
    """Save model checkpoint."""
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'global_step': global_step,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'val_loss': val_loss,
        'config': config,
    }
    
    # Save regular checkpoint
    path = os.path.join(checkpoint_dir, f'checkpoint_epoch_{epoch}.pt')
    torch.save(checkpoint, path)
    print(f"  Saved checkpoint: {path}")
    
    # Save best model
    if is_best:
        best_path = os.path.join(checkpoint_dir, 'best_model.pt')
        torch.save(checkpoint, best_path)
        print(f"  Saved best model: {best_path}")


def load_checkpoint(
    checkpoint_path: str,
    model: nn.Module,
    optimizer: optim.Optimizer = None,
    scheduler = None,
    device: torch.device = None,
) -> dict:
    """Load model checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    if scheduler is not None:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    return checkpoint


def main():
    parser = argparse.ArgumentParser(description='Train excavator frame predictor')
    parser.add_argument('--config', type=str, default='config.yaml', help='Path to config file')
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume from')
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Setup device
    device = get_device(config['device'])
    print(f"Using device: {device}")
    
    # Create dataset
    print("\nLoading dataset...")
    DatasetClass = ExcavatorDatasetCached if config['data']['cache_frames'] else ExcavatorDataset
    
    dataset = DatasetClass(
        data_dir=config['data']['data_dir'],
        future_offset=config['data']['future_offset'],
        frame_size=tuple(config['data']['frame_size']),
        bins=config['data']['num_bins'],
    )
    
    # Create train/val split
    train_indices, val_indices = create_train_val_split(
        dataset, val_ratio=config['data']['val_ratio'], by_session=True
    )
    
    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices)
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        num_workers=config['data']['num_workers'],
        pin_memory=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=config['data']['num_workers'],
        pin_memory=True,
    )
    
    # Create model
    print("\nCreating model...")
    model = create_model(config, device)
    print(f"Model parameters: {model.get_num_params():,}")
    
    # Create optimizer and scheduler
    optimizer = create_optimizer(model, config)
    scheduler = create_scheduler(optimizer, config, len(train_loader))
    loss_fn = create_loss_fn(config)
    
    # Setup logging
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_dir = os.path.join(config['logging']['log_dir'], timestamp)
    writer = SummaryWriter(log_dir)
    print(f"Logging to: {log_dir}")
    
    # Resume from checkpoint if specified
    start_epoch = 0
    global_step = 0
    best_val_loss = float('inf')
    
    if args.resume:
        print(f"\nResuming from checkpoint: {args.resume}")
        checkpoint = load_checkpoint(args.resume, model, optimizer, scheduler, device)
        start_epoch = checkpoint['epoch'] + 1
        global_step = checkpoint['global_step']
        best_val_loss = checkpoint.get('val_loss', float('inf'))
    
    # Training loop
    print("\nStarting training...")
    checkpoint_dir = config['training']['checkpoint_dir']
    
    for epoch in range(start_epoch, config['training']['epochs']):
        print(f"\nEpoch {epoch + 1}/{config['training']['epochs']}")
        
        # Train
        train_loss, global_step = train_epoch(
            model, train_loader, optimizer, scheduler, loss_fn,
            device, epoch, writer, config, global_step
        )
        print(f"  Train Loss: {train_loss:.6f}")
        
        # Validate
        val_loss = validate(model, val_loader, loss_fn, device, epoch, writer)
        print(f"  Val Loss: {val_loss:.6f}")
        
        # Check if best
        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
            print(f"  New best model!")
        
        # Save checkpoint
        if (epoch + 1) % config['training']['save_every'] == 0 or is_best:
            save_checkpoint(
                model, optimizer, scheduler, epoch, global_step,
                val_loss, config, checkpoint_dir, is_best
            )
    
    writer.close()
    print("\nTraining complete!")


if __name__ == "__main__":
    main()
