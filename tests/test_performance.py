import torch
import sys
import os
import time
import argparse

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.gcn_layer import GCN
from utils.data_loader import load_qm9, create_dataloader
from utils.trainer import Trainer
import numpy as np


def benchmark_forward_backward_separate(batch_size=128, num_iterations=100, dataset='qm9', 
                                       num_layers=8, hidden_dim=32):
    """
    Benchmark forward pass, backward pass, and overall separately.
    Compares Custom CUDA kernel vs PyG GCNConv.
    """
    print("\n" + "=" * 80)
    print(f"Detailed Forward/Backward Benchmark (Dataset: {dataset.upper()})")
    print(f"Custom CUDA Kernel vs PyG GCNConv")
    print("=" * 80)
    
    if not torch.cuda.is_available():
        print("CUDA not available, skipping benchmark")
        return
    
    device = 'cuda'
    
    if dataset == 'qm9':
        print("\nLoading QM9 dataset...")
        graphs = load_qm9(root='./data')
        num_features = 11
        print(f"Dataset features: {num_features}")
        print(f"Hidden dim: {hidden_dim}")
    elif dataset == 'zinc':
        print("\nLoading ZINC dataset...")
        from utils.data_loader import load_zinc
        train_graphs, val_graphs, test_graphs = load_zinc(root='./data', subset=True)
        graphs = train_graphs + val_graphs + test_graphs
        num_features = 28
        print(f"Dataset features: {num_features}")
        print(f"Hidden dim: {hidden_dim}")
    else:
        print(f"Dataset {dataset} not supported")
        return
    
    # Take subset for benchmarking
    graphs = graphs[:1000]
    
    # Create dataloader
    test_loader = create_dataloader(graphs, batch_size=batch_size, shuffle=False)
    
    # Get a batch for benchmarking
    batch = next(iter(test_loader))
    batch = batch._replace(
        x=batch.x.to(device),
        edge_index=batch.edge_index.to(device),
        batch=batch.batch.to(device),
        y=batch.y.to(device)
    )
    
    print(f"\nBatch info:")
    print(f"  Graphs: {batch.num_graphs}")
    print(f"  Total nodes: {batch.x.size(0)}")
    print(f"  Total edges: {batch.edge_index.size(1)}")
    print(f"  Avg nodes per graph: {batch.x.size(0) / batch.num_graphs:.1f}")
    print(f"  Avg edges per graph: {batch.edge_index.size(1) / batch.num_graphs:.1f}")
    
    results = {}
    
    for use_custom in [False, True]:
        kernel_name = "Custom Kernel" if use_custom else "PyG GCNConv"
        print(f"\n{'-' * 80}")
        print(f"Benchmarking: {kernel_name}")
        print(f"{'-' * 80}")
        
        # Create model
        model = GCN(
            num_features=num_features,
            hidden_dim=hidden_dim,
            num_classes=1,
            num_layers=num_layers,
            dropout=0.0,
            use_custom_kernel=use_custom
        ).to(device)
        
        criterion = torch.nn.MSELoss()
        
        # Warmup
        print("Warming up...")
        model.train()
        for _ in range(20):
            model.zero_grad()
            output = model(batch)
            loss = criterion(output.squeeze(), batch.y)
            loss.backward()
        
        torch.cuda.synchronize()
        
        # Benchmark FORWARD ONLY (with graph building overhead for accurate subtraction)
        print(f"\nBenchmarking forward pass ({num_iterations} iterations)...")
        model.train()  # Must match the Total Time measurement environment
        
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        
        start_event.record()
        for _ in range(num_iterations):
            output = model(batch)
            loss = criterion(output.squeeze(), batch.y)
            # Graph is built but we don't call backward
            # Detach to prevent memory accumulation
            loss.detach()
        end_event.record()

        torch.cuda.synchronize()
        
        forward_time = start_event.elapsed_time(end_event) / num_iterations
        
        # Benchmark FORWARD + BACKWARD (total training iteration time)
        print(f"Benchmarking forward + backward ({num_iterations} iterations)...")
        model.train()
        
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        
        start_event.record()
        for _ in range(num_iterations):
            model.zero_grad()
            output = model(batch)
            loss = criterion(output.squeeze(), batch.y)
            loss.backward()
        end_event.record()
        
        torch.cuda.synchronize()
        
        forward_backward_time = start_event.elapsed_time(end_event) / num_iterations
        
        # Backward time calculated by subtraction
        backward_time = forward_backward_time - forward_time
        
        results[kernel_name] = {
            'forward': forward_time,
            'backward': backward_time,
            'forward_backward': forward_backward_time
        }
        
        print(f"  Forward only:      {forward_time:.3f} ms")
        print(f"  Backward only:     {backward_time:.3f} ms")
        print(f"  Forward+Backward:  {forward_backward_time:.3f} ms")
    
    # Compare results
    print("\n" + "=" * 80)
    print("DETAILED BENCHMARK RESULTS")
    print("=" * 80)
    
    pyg = results["PyG GCNConv"]
    custom = results["Custom Kernel"]
    
    forward_speedup = pyg['forward'] / custom['forward']
    backward_speedup = pyg['backward'] / custom['backward']
    total_speedup = pyg['forward_backward'] / custom['forward_backward']
    
    print(f"\nFORWARD PASS (with graph building):")
    print(f"  PyG GCNConv:       {pyg['forward']:.3f} ms")
    print(f"  Custom Kernel:     {custom['forward']:.3f} ms")
    print(f"  Speedup:           {forward_speedup:.2f}x")
    if forward_speedup > 1.0:
        print(f"  ✓ Custom kernel is {forward_speedup:.2f}x FASTER")
    else:
        print(f"  ⚠ Custom kernel is {1/forward_speedup:.2f}x SLOWER")
    
    print(f"\nBACKWARD PASS:")
    print(f"  PyG GCNConv:       {pyg['backward']:.3f} ms")
    print(f"  Custom Kernel:     {custom['backward']:.3f} ms")
    print(f"  Speedup:           {backward_speedup:.2f}x")
    if backward_speedup > 1.0:
        print(f"  ✓ Custom kernel is {backward_speedup:.2f}x FASTER")
    else:
        print(f"  ⚠ Custom kernel is {1/backward_speedup:.2f}x SLOWER")
    
    print(f"\nTOTAL (Forward + Backward):")
    print(f"  PyG GCNConv:       {pyg['forward_backward']:.3f} ms")
    print(f"  Custom Kernel:     {custom['forward_backward']:.3f} ms")
    print(f"  Speedup:           {total_speedup:.2f}x")
    if total_speedup > 1.0:
        print(f"  ✓ Custom kernel is {total_speedup:.2f}x FASTER")
    else:
        print(f"  ⚠ Custom kernel is {1/total_speedup:.2f}x SLOWER")
    
    print("=" * 80)
    
    return results


def benchmark_forward_pass(batch_size=128, num_iterations=100, dataset='qm9', 
                                       num_layers=8, hidden_dim=32):
    """
    Benchmark forward pass speed for custom kernel vs PyG.
    """
    print("\n" + "=" * 80)
    print(f"Forward Pass Benchmark (Dataset: {dataset.upper()})")
    print("=" * 80)
    
    if not torch.cuda.is_available():
        print("CUDA not available, skipping benchmark")
        return
    
    device = 'cuda'
    
    # Load dataset
    if dataset == 'qm9':
        print("\nLoading QM9 dataset...")
        graphs = load_qm9(root='./data')
        num_features = 11
        print(f"Dataset features: {num_features}")
        print(f"Hidden dim: {hidden_dim}")
    elif dataset == 'zinc':
        print("\nLoading ZINC dataset...")
        from utils.data_loader import load_zinc
        train_graphs, val_graphs, test_graphs = load_zinc(root='./data', subset=True)
        graphs = train_graphs + val_graphs + test_graphs
        num_features = 28
        print(f"Dataset features: {num_features}")
        print(f"Hidden dim: {hidden_dim}")
    else:
        print(f"Dataset {dataset} not supported")
        return
    
    # Take subset for benchmarking
    graphs = graphs[:1000]
    
    # Create dataloader
    test_loader = create_dataloader(graphs, batch_size=batch_size, shuffle=False)
    
    # Get a batch for benchmarking
    batch = next(iter(test_loader))
    batch = batch._replace(
        x=batch.x.to(device),
        edge_index=batch.edge_index.to(device),
        batch=batch.batch.to(device),
        y=batch.y.to(device)
    )
    
    print(f"\nBatch info:")
    print(f"  Graphs: {batch.num_graphs}")
    print(f"  Total nodes: {batch.x.size(0)}")
    print(f"  Total edges: {batch.edge_index.size(1)}")
    print(f"  Avg nodes per graph: {batch.x.size(0) / batch.num_graphs:.1f}")
    print(f"  Avg edges per graph: {batch.edge_index.size(1) / batch.num_graphs:.1f}")
    
    results = {}
    
    for use_custom in [False, True]:
        kernel_name = "Custom Kernel" if use_custom else "PyG GCNConv"
        print(f"\n{'-' * 40}")
        print(f"Benchmarking: {kernel_name}")
        print(f"{'-' * 40}")
        
        # Create model
        model = GCN(
            num_features=num_features,
            hidden_dim=hidden_dim,
            num_classes=1,
            num_layers=num_layers,
            dropout=0.0,
            use_custom_kernel=use_custom
        ).to(device)
        
        model.eval()
        
        # Warmup
        print("Warming up...")
        with torch.no_grad():
            for _ in range(20):
                _ = model(batch)
        
        torch.cuda.synchronize()
        
        # Benchmark
        print(f"Running {num_iterations} iterations...")
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        
        with torch.no_grad():
            start_event.record()
            for _ in range(num_iterations):
                _ = model(batch)
            end_event.record()
        
        torch.cuda.synchronize()
        
        total_time_ms = start_event.elapsed_time(end_event)
        avg_time_ms = total_time_ms / num_iterations
        
        results[kernel_name] = avg_time_ms
        
        print(f"Average time: {avg_time_ms:.3f} ms")
    
    # Compare results
    print("\n" + "=" * 80)
    print("BENCHMARK RESULTS")
    print("=" * 80)
    
    pyg_time = results["PyG GCNConv"]
    custom_time = results["Custom Kernel"]
    speedup = pyg_time / custom_time
    
    print(f"\nPyG GCNConv:       {pyg_time:.3f} ms")
    print(f"Custom Kernel:     {custom_time:.3f} ms")
    print(f"Speedup:           {speedup:.2f}x")
    
    if speedup > 1.0:
        print(f"\n✓ Custom kernel is {speedup:.2f}x FASTER")
    else:
        print(f"\n⚠ Custom kernel is {1/speedup:.2f}x SLOWER")
    
    print("=" * 80)
    
    return results


def run_all_benchmarks(dataset='qm9', batch_size=128, num_layers=8, hidden_dim=32, num_epochs=10):
    """Run all performance benchmarks."""
    print("\n" + "=" * 80)
    print("RUNNING PERFORMANCE BENCHMARKS")
    print("=" * 80)

    # Pass parameters to each benchmark
    benchmark_forward_backward_separate(
        batch_size=batch_size,
        num_iterations=100,
        dataset=dataset,
        num_layers=num_layers,
        hidden_dim=hidden_dim
    )
    
    print("\n" + "=" * 80)
    print("ALL BENCHMARKS COMPLETE")
    print("=" * 80)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Benchmark GCN performance')
    parser.add_argument('--dataset', type=str, default='qm9', choices=['qm9', 'zinc'],
                        help='Dataset to use (qm9 or zinc)')
    parser.add_argument('--batch-size', type=int, default=128,
                        help='Batch size for benchmarking')
    parser.add_argument('--num-layers', type=int, default=8,
                        help='Number of GCN layers')
    parser.add_argument('--hidden-dim', type=int, default=32,
                        help='Hidden dimension')
    parser.add_argument('--num-epochs', type=int, default=10,
                        help='Number of training epochs')
    
    args = parser.parse_args()
    
    print(f"\n{'=' * 80}")
    print(f"Configuration:")
    print(f"  Dataset: {args.dataset.upper()}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Num layers: {args.num_layers}")
    print(f"  Hidden dim: {args.hidden_dim}")
    print(f"{'=' * 80}")
    
    run_all_benchmarks(
        dataset=args.dataset,
        batch_size=args.batch_size,
        num_layers=args.num_layers,
        hidden_dim=args.hidden_dim,
        num_epochs=args.num_epochs
    )

# python tests/test_perf_3.py

# python tests/test_perf_3.py --dataset zinc --batch-size 512 --num-layers 5 --num-epochs 100