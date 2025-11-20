import argparse
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.gcn_layer import GCN
from utils.data_loader import load_qm9, load_zinc, create_dataloader, split_dataset
from utils.trainer import Trainer


def set_seed(seed):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def plot_training_curves(history, save_path='training_curves.png'):
    """Plot and save training curves."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Loss curve
    axes[0].plot(history['train_loss'], label='Train Loss', linewidth=2)
    axes[0].plot(history['val_loss'], label='Val Loss', linewidth=2)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training and Validation Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Metric curve
    metric_name = 'MAE'
    axes[1].plot(history['train_metric'], label=f'Train {metric_name}', linewidth=2)
    axes[1].plot(history['val_metric'], label=f'Val {metric_name}', linewidth=2)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel(metric_name)
    axes[1].set_title(f'Training and Validation {metric_name}')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nTraining curves saved to {save_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Train GCN on molecular graphs')
    
    # Dataset arguments
    parser.add_argument('--dataset', type=str, default='qm9',
                       choices=['qm9', 'zinc'],
                       help='Dataset to use')
    parser.add_argument('--data_root', type=str, default='./data',
                       help='Root directory for data')
    
    # Model arguments
    parser.add_argument('--hidden_dim', type=int, default=32,
                       help='Hidden dimension size')
    parser.add_argument('--num_layers', type=int, default=5,
                       help='Number of GCN layers')
    parser.add_argument('--dropout', type=float, default=0.5,
                       help='Dropout rate')
    parser.add_argument('--use_custom_kernel', action='store_true',
                       help='Use custom CUDA kernel (vs PyG baseline)')
    
    # Training arguments
    parser.add_argument('--batch_size', type=int, default=256,
                       help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of training epochs')
    parser.add_argument('--log_interval', type=int, default=10,
                       help='Log progress every N epochs')
    
    # Other arguments
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use (cuda or cpu)')
    parser.add_argument('--num_workers', type=int, default=0,
                       help='Number of data loading workers')
    parser.add_argument('--benchmark', action='store_true',
                       help='Run forward pass benchmark after training')
    
    args = parser.parse_args()
    
    # Set random seed
    set_seed(args.seed)
    
    # Check device availability
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        args.device = 'cpu'
    
    print("=" * 80)
    print("GCN Training on Small Molecular Graphs")
    print("=" * 80)
    print(f"Dataset: {args.dataset}")
    print(f"Device: {args.device}")
    print(f"Using custom kernel: {args.use_custom_kernel}")
    print(f"Hidden dim: {args.hidden_dim}")
    print(f"Num layers: {args.num_layers}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    print(f"Epochs: {args.epochs}")
    print("=" * 80)
    
    # Load dataset
    if args.dataset == 'qm9':
        print("\nLoading QM9 dataset...")
        graphs = load_qm9(root=args.data_root, target_property=7)
        num_features = 11
        num_classes = 1  # Regression task
        task = 'regression'
        
        # Split dataset
        train_graphs, val_graphs, test_graphs = split_dataset(
            graphs, train_ratio=0.8, val_ratio=0.1, seed=args.seed
        )
    
    elif args.dataset == 'zinc':
        print("\nLoading ZINC dataset...")
        train_graphs, val_graphs, test_graphs = load_zinc(
            root=args.data_root, subset=False
        )
        num_features = 28
        num_classes = 1  # Regression task
        task = 'regression'
    
    print(f"Train: {len(train_graphs)}, Val: {len(val_graphs)}, Test: {len(test_graphs)}")
    
    # Create dataloaders
    train_loader = create_dataloader(
        train_graphs, args.batch_size, shuffle=True, num_workers=args.num_workers
    )
    val_loader = create_dataloader(
        val_graphs, args.batch_size, shuffle=False, num_workers=args.num_workers
    )
    test_loader = create_dataloader(
        test_graphs, args.batch_size, shuffle=False, num_workers=args.num_workers
    )

    # Get actual feature dimension from data
    sample_batch = next(iter(train_loader))
    num_features = sample_batch.x.shape[1]

    # Create model
    print("\nCreating model...")
    model = GCN(
        num_features=num_features,
        hidden_dim=args.hidden_dim,
        num_classes=num_classes,
        num_layers=args.num_layers,
        dropout=args.dropout,
        use_custom_kernel=args.use_custom_kernel
    )
    
    # Count parameters
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Number of trainable parameters: {num_params:,}")
    
    # Create optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # Debug info
    batch = next(iter(train_loader))
    print(f"Batch.x shape: {batch.x.shape}")
    print(f"Data features: {batch.x.shape[1]}")
    if model.use_custom_kernel:
        print(f"Model weight[0] shape: {model.weights[0].shape}")
    else:
        print(f"Model conv[0] weight shape: {model.convs[0].lin.weight.shape}")
    
    # Create trainer
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        device=args.device,
        task=task
    )
    
    # Train model
    history = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=args.epochs,
        log_interval=args.log_interval
    )
    
    # Evaluate on test set
    print("\n" + "=" * 80)
    print("Evaluating on test set...")
    test_loss, test_metric = trainer.evaluate(test_loader)
    metric_name = 'MAE' if task == 'regression' else 'Accuracy'
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test {metric_name}: {test_metric:.4f}")
    print("=" * 80)
    
    # Plot training curves
    plot_training_curves(history, save_path=f'training_curves_{args.dataset}.png')
    
    # Benchmark if requested
    if args.benchmark and args.device == 'cuda':
        print("\n" + "=" * 80)
        print("Running forward pass benchmark...")
        avg_time = trainer.benchmark_forward_pass(test_loader, num_iterations=100)
        print(f"Average forward pass time: {avg_time:.3f} ms")
        print("=" * 80)
    
    # Print memory usage
    if args.device == 'cuda':
        max_memory_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        print(f"\nMax GPU memory allocated: {max_memory_mb:.2f} MB")
    
    print("\nTraining complete!")


if __name__ == '__main__':
    main()