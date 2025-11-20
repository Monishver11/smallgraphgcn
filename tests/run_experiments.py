import torch
import sys
import os
import time
import argparse
import json
from datetime import datetime
from itertools import product

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.gcn_layer import GCN
from utils.data_loader import load_qm9, load_zinc, create_dataloader
import numpy as np


def run_single_experiment(batch_size, num_layers, hidden_dim, dataset, num_iterations=50, device='cuda'):
    """
    Run a single experiment configuration and return timing results.
    """
    # Load dataset
    if dataset == 'qm9':
        graphs = load_qm9(root='./data')
        num_features = 11
    elif dataset == 'zinc':
        train_graphs, val_graphs, test_graphs = load_zinc(root='./data', subset=True)
        graphs = train_graphs + val_graphs + test_graphs
        num_features = 28
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    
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
    
    results = {}
    
    for use_custom in [False, True]:
        kernel_name = "custom" if use_custom else "pyg"
        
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
        model.train()
        for _ in range(10):
            model.zero_grad()
            output = model(batch)
            loss = criterion(output.squeeze(), batch.y)
            loss.backward()
        
        torch.cuda.synchronize()
        
        # Benchmark FORWARD ONLY (with graph building overhead for accurate subtraction)
        model.train()  # Must match the Total Time measurement environment
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        
        start_event.record()
        for _ in range(num_iterations):
            output = model(batch)
            loss = criterion(output.squeeze(), batch.y)
            loss.detach()  # Prevent memory accumulation
        end_event.record()
        
        torch.cuda.synchronize()
        forward_time = start_event.elapsed_time(end_event) / num_iterations
        
        # Benchmark FORWARD + BACKWARD (total training iteration time)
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
            'forward_ms': forward_time,
            'backward_ms': backward_time,
            'forward_backward_ms': forward_backward_time
        }
    
    # Calculate speedups (PyG vs Custom)
    pyg = results['pyg']
    custom = results['custom']
    
    return {
        'pyg': pyg,
        'custom': custom,
        'speedup': {
            'forward': pyg['forward_ms'] / custom['forward_ms'] if custom['forward_ms'] > 0 else 0,
            'backward': pyg['backward_ms'] / custom['backward_ms'] if custom['backward_ms'] > 0 else 0,
            'forward_backward': pyg['forward_backward_ms'] / custom['forward_backward_ms'] if custom['forward_backward_ms'] > 0 else 0
        },
        'batch_info': {
            'num_graphs': batch.num_graphs,
            'total_nodes': batch.x.size(0),
            'total_edges': batch.edge_index.size(1),
            'avg_nodes_per_graph': batch.x.size(0) / batch.num_graphs,
            'avg_edges_per_graph': batch.edge_index.size(1) / batch.num_graphs
        }
    }


def run_experiment_with_repeats(config, num_repeats=3, num_iterations=50):
    """
    Run an experiment multiple times and average the results.
    """
    all_results = []
    
    for repeat in range(num_repeats):
        try:
            result = run_single_experiment(
                batch_size=config['batch_size'],
                num_layers=config['num_layers'],
                hidden_dim=config['hidden_dim'],
                dataset=config['dataset'],
                num_iterations=num_iterations
            )
            all_results.append(result)
        except Exception as e:
            print(f"  Repeat {repeat + 1} failed: {e}")
            continue
    
    if not all_results:
        return None
    
    # Average the results
    avg_result = {
        'pyg': {
            'forward_ms': np.mean([r['pyg']['forward_ms'] for r in all_results]),
            'backward_ms': np.mean([r['pyg']['backward_ms'] for r in all_results]),
            'forward_backward_ms': np.mean([r['pyg']['forward_backward_ms'] for r in all_results])
        },
        'custom': {
            'forward_ms': np.mean([r['custom']['forward_ms'] for r in all_results]),
            'backward_ms': np.mean([r['custom']['backward_ms'] for r in all_results]),
            'forward_backward_ms': np.mean([r['custom']['forward_backward_ms'] for r in all_results])
        },
        'speedup': {
            'forward': np.mean([r['speedup']['forward'] for r in all_results]),
            'backward': np.mean([r['speedup']['backward'] for r in all_results]),
            'forward_backward': np.mean([r['speedup']['forward_backward'] for r in all_results])
        },
        'std': {
            'forward_speedup': np.std([r['speedup']['forward'] for r in all_results]),
            'backward_speedup': np.std([r['speedup']['backward'] for r in all_results]),
            'forward_backward_speedup': np.std([r['speedup']['forward_backward'] for r in all_results])
        },
        'batch_info': all_results[0]['batch_info'],
        'num_repeats': len(all_results)
    }
    
    return avg_result


def run_all_experiments(output_file='experiment_results.json', num_repeats=3, num_iterations=50):
    """
    Run all experiment configurations and save results.
    """
    # Define experiment configurations
    datasets = ['qm9', 'zinc']
    batch_sizes = [512, 1024]
    num_layers_list = [4, 8, 16, 24, 32, 48, 64]
    hidden_dims = [32]
    
    # Generate all configurations
    configs = []
    for dataset, batch_size, num_layers, hidden_dim in product(datasets, batch_sizes, num_layers_list, hidden_dims):
        configs.append({
            'dataset': dataset,
            'batch_size': batch_size,
            'num_layers': num_layers,
            'hidden_dim': hidden_dim
        })
    
    print(f"\n{'=' * 80}")
    print(f"RUNNING {len(configs)} EXPERIMENT CONFIGURATIONS")
    print(f"Comparing: Custom CUDA Kernel vs PyG GCNConv")
    print(f"Each configuration will be repeated {num_repeats} times")
    print(f"{'=' * 80}\n")
    
    results = []
    start_time = time.time()
    
    for i, config in enumerate(configs):
        print(f"\n[{i + 1}/{len(configs)}] Running: {config}")
        
        try:
            result = run_experiment_with_repeats(config, num_repeats, num_iterations)
            
            if result:
                experiment_result = {
                    'config': config,
                    'results': result,
                    'timestamp': datetime.now().isoformat()
                }
                results.append(experiment_result)
                
                # Print summary
                print(f"  Forward:  {result['speedup']['forward']:.2f}x (±{result['std']['forward_speedup']:.2f})")
                print(f"  Backward: {result['speedup']['backward']:.2f}x (±{result['std']['backward_speedup']:.2f})")
                print(f"  Total:    {result['speedup']['forward_backward']:.2f}x (±{result['std']['forward_backward_speedup']:.2f})")
            else:
                print(f"  FAILED: No valid results")
                
        except Exception as e:
            print(f"  ERROR: {e}")
            continue
        
        # Save intermediate results
        save_results(results, output_file)
    
    total_time = time.time() - start_time
    print(f"\n{'=' * 80}")
    print(f"ALL EXPERIMENTS COMPLETE")
    print(f"Total time: {total_time / 60:.1f} minutes")
    print(f"Results saved to: {output_file}")
    print(f"{'=' * 80}\n")
    
    # Generate summary report
    generate_summary_report(results, output_file.replace('.json', '_summary.txt'))
    
    return results


def save_results(results, output_file):
    """Save results to JSON file."""
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)


def generate_summary_report(results, output_file):
    """Generate a human-readable summary report."""
    with open(output_file, 'w') as f:
        f.write("=" * 100 + "\n")
        f.write("GCN KERNEL PERFORMANCE EXPERIMENT RESULTS\n")
        f.write("Custom CUDA Kernel vs PyG GCNConv\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 100 + "\n\n")
        
        # Group results by dataset
        for dataset in ['qm9', 'zinc']:
            dataset_results = [r for r in results if r['config']['dataset'] == dataset]
            if not dataset_results:
                continue
            
            f.write(f"\n{'=' * 100}\n")
            f.write(f"DATASET: {dataset.upper()}\n")
            f.write(f"{'=' * 100}\n\n")
            
            # Table header
            f.write(f"{'Batch':<8} {'Layers':<8} {'Hidden':<8} "
                   f"{'Fwd':<10} {'Bwd':<10} {'Total':<10} "
                   f"{'PyG(ms)':<12} {'Custom(ms)':<12}\n")
            f.write("-" * 100 + "\n")
            
            # Sort by configuration
            dataset_results.sort(key=lambda x: (
                x['config']['batch_size'],
                x['config']['num_layers'],
                x['config']['hidden_dim']
            ))
            
            for r in dataset_results:
                config = r['config']
                res = r['results']
                
                fwd_speedup = f"{res['speedup']['forward']:.2f}x"
                bwd_speedup = f"{res['speedup']['backward']:.2f}x"
                total_speedup = f"{res['speedup']['forward_backward']:.2f}x"
                
                pyg_total = f"{res['pyg']['forward_backward_ms']:.2f}"
                custom_total = f"{res['custom']['forward_backward_ms']:.2f}"
                
                f.write(f"{config['batch_size']:<8} {config['num_layers']:<8} {config['hidden_dim']:<8} "
                       f"{fwd_speedup:<10} {bwd_speedup:<10} {total_speedup:<10} "
                       f"{pyg_total:<12} {custom_total:<12}\n")
            
            f.write("\n")
        
        # Best configurations
        f.write("\n" + "=" * 100 + "\n")
        f.write("TOP 10 CONFIGURATIONS BY FORWARD SPEEDUP\n")
        f.write("=" * 100 + "\n\n")
        
        sorted_by_forward = sorted(results, key=lambda x: x['results']['speedup']['forward'], reverse=True)[:10]
        for i, r in enumerate(sorted_by_forward):
            config = r['config']
            res = r['results']
            f.write(f"{i + 1}. {config['dataset'].upper()} | "
                   f"batch={config['batch_size']}, layers={config['num_layers']}, hidden={config['hidden_dim']} | "
                   f"Forward: {res['speedup']['forward']:.2f}x, Total: {res['speedup']['forward_backward']:.2f}x\n")
        
        f.write("\n" + "=" * 100 + "\n")
        f.write("TOP 10 CONFIGURATIONS BY TOTAL SPEEDUP\n")
        f.write("=" * 100 + "\n\n")
        
        sorted_by_total = sorted(results, key=lambda x: x['results']['speedup']['forward_backward'], reverse=True)[:10]
        for i, r in enumerate(sorted_by_total):
            config = r['config']
            res = r['results']
            f.write(f"{i + 1}. {config['dataset'].upper()} | "
                   f"batch={config['batch_size']}, layers={config['num_layers']}, hidden={config['hidden_dim']} | "
                   f"Forward: {res['speedup']['forward']:.2f}x, Total: {res['speedup']['forward_backward']:.2f}x\n")
        
        # Configurations where custom is slower
        slower_configs = [r for r in results if r['results']['speedup']['forward_backward'] < 1.0]
        if slower_configs:
            f.write("\n" + "=" * 100 + "\n")
            f.write(f"CONFIGURATIONS WHERE CUSTOM KERNEL IS SLOWER ({len(slower_configs)} total)\n")
            f.write("=" * 100 + "\n\n")
            
            for r in slower_configs[:10]:
                config = r['config']
                res = r['results']
                f.write(f"  {config['dataset'].upper()} | "
                       f"batch={config['batch_size']}, layers={config['num_layers']}, hidden={config['hidden_dim']} | "
                       f"Total: {res['speedup']['forward_backward']:.2f}x\n")
        
        # Summary statistics
        if results:
            all_speedups = [r['results']['speedup']['forward_backward'] for r in results]
            f.write("\n" + "=" * 100 + "\n")
            f.write("SUMMARY STATISTICS\n")
            f.write("=" * 100 + "\n\n")
            f.write(f"Total configurations tested: {len(results)}\n")
            f.write(f"Average total speedup: {np.mean(all_speedups):.2f}x\n")
            f.write(f"Median total speedup: {np.median(all_speedups):.2f}x\n")
            f.write(f"Max total speedup: {np.max(all_speedups):.2f}x\n")
            f.write(f"Min total speedup: {np.min(all_speedups):.2f}x\n")
            f.write(f"Configs where custom is faster: {sum(1 for s in all_speedups if s > 1.0)}\n")
            f.write(f"Configs where custom is slower: {sum(1 for s in all_speedups if s < 1.0)}\n")
        
        f.write("\n" + "=" * 100 + "\n")
        f.write("END OF REPORT\n")
        f.write("=" * 100 + "\n")
    
    print(f"Summary report saved to: {output_file}")


def run_quick_test(output_file='quick_test_results.json', num_repeats=2, num_iterations=30):
    """
    Run a quick subset of experiments for testing.
    """
    datasets = ['zinc']
    batch_sizes = [128, 256]
    num_layers_list = [3, 8, 16]
    hidden_dims = [32, 64]
    
    configs = []
    for dataset, batch_size, num_layers, hidden_dim in product(datasets, batch_sizes, num_layers_list, hidden_dims):
        configs.append({
            'dataset': dataset,
            'batch_size': batch_size,
            'num_layers': num_layers,
            'hidden_dim': hidden_dim
        })
    
    print(f"\n{'=' * 80}")
    print(f"RUNNING QUICK TEST: {len(configs)} configurations")
    print(f"Comparing: Custom CUDA Kernel vs PyG GCNConv")
    print(f"{'=' * 80}\n")
    
    results = []
    
    for i, config in enumerate(configs):
        print(f"\n[{i + 1}/{len(configs)}] {config}")
        
        try:
            result = run_experiment_with_repeats(config, num_repeats, num_iterations)
            if result:
                results.append({'config': config, 'results': result, 'timestamp': datetime.now().isoformat()})
                print(f"  Fwd: {result['speedup']['forward']:.2f}x | "
                      f"Bwd: {result['speedup']['backward']:.2f}x | "
                      f"Total: {result['speedup']['forward_backward']:.2f}x")
        except Exception as e:
            print(f"  ERROR: {e}")
    
    save_results(results, output_file)
    generate_summary_report(results, output_file.replace('.json', '_summary.txt'))
    
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run GCN kernel performance experiments')
    parser.add_argument('--mode', type=str, default='quick', choices=['quick', 'full'],
                        help='Experiment mode: quick (subset) or full (all configurations)')
    parser.add_argument('--output', type=str, default='experiment_results.json',
                        help='Output file for results')
    parser.add_argument('--repeats', type=int, default=3,
                        help='Number of times to repeat each experiment')
    parser.add_argument('--iterations', type=int, default=50,
                        help='Number of iterations per timing measurement')
    
    args = parser.parse_args()
    
    if not torch.cuda.is_available():
        print("ERROR: CUDA not available")
        sys.exit(1)
    
    print(f"\nDevice: {torch.cuda.get_device_name(0)}")
    print(f"CUDA Version: {torch.version.cuda}")
    
    if args.mode == 'quick':
        run_quick_test(
            output_file=args.output,
            num_repeats=args.repeats,
            num_iterations=args.iterations
        )
    else:
        run_all_experiments(
            output_file=args.output,
            num_repeats=args.repeats,
            num_iterations=args.iterations
        )


# Quick test (12 configurations, ~5-10 minutes)
# python tests/run_experiments.py --mode quick --output quick_results.json --repeats 2

# Full experiments (192 configurations, ~2-3 hours)
# python tests/run_experiments.py --mode full --output full_results.json --repeats 3