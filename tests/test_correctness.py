import torch
import torch.nn as nn
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.gcn_layer import GCN
from utils.data_loader import batch_graphs
import numpy as np


def create_dummy_graph(num_nodes=5, num_features=8, num_edges=12, seed=42):
    """Create a small dummy graph for testing."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    x = torch.randn(num_nodes, num_features)
    
    # Create random edges
    edge_index = torch.randint(0, num_nodes, (2, num_edges))
    
    # Make edges undirected by adding reverse edges
    # This is important for symmetric normalization to work correctly
    edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)
    
    # Remove duplicate edges
    edge_index = torch.unique(edge_index, dim=1)
    
    y = torch.randn(1)
    
    return {
        'x': x,
        'edge_index': edge_index,
        'y': y,
        'num_nodes': num_nodes
    }


def test_forward_pass_correctness():
    """Test that custom kernel and PyG baseline produce similar outputs."""
    print("\n" + "=" * 80)
    print("Testing Forward Pass Correctness (Custom Kernel vs PyG)")
    print("=" * 80)
    
    graph = create_dummy_graph(num_nodes=10, num_features=8, num_edges=20)
    batch = batch_graphs([graph])
    
    if torch.cuda.is_available():
        batch = batch._replace(
            x=batch.x.cuda(),
            edge_index=batch.edge_index.cuda(),
            batch=batch.batch.cuda(),
            y=batch.y.cuda()
        )
        device = 'cuda'
    else:
        device = 'cpu'
        print("WARNING: CUDA not available, testing on CPU")
    
    num_features = graph['x'].size(1)
    hidden_dim = 16
    num_classes = 1
    
    # Test with different number of layers
    for num_layers in [1, 2, 3]:
        print(f"\n--- Testing with {num_layers} layer(s) ---")
        
        # Custom kernel model
        model_custom = GCN(
            num_features=num_features,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            num_layers=num_layers,
            dropout=0.0,
            use_custom_kernel=True
        ).to(device)
        
        # PyG baseline model
        model_pyg = GCN(
            num_features=num_features,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            num_layers=num_layers,
            dropout=0.0,
            use_custom_kernel=False
        ).to(device)
        
        # Copy weights from custom to PyG
        model_custom.copy_weights_to_pyg(model_pyg)
        
        model_custom.eval()
        model_pyg.eval()
        
        with torch.no_grad():
            output_custom = model_custom(batch)
            output_pyg = model_pyg(batch)
        
        diff = torch.abs(output_custom - output_pyg).max().item()
        relative_diff = diff / (torch.abs(output_pyg).max().item() + 1e-8)
        
        print(f"  Max absolute difference: {diff:.2e}")
        print(f"  Max relative difference: {relative_diff:.2e}")
        print(f"  Custom: {output_custom.item():.6f}, PyG: {output_pyg.item():.6f}")
    
    # Final test with 3 layers
    num_layers = 3
    model_custom = GCN(
        num_features=num_features,
        hidden_dim=hidden_dim,
        num_classes=num_classes,
        num_layers=num_layers,
        dropout=0.0,
        use_custom_kernel=True
    ).to(device)
    
    model_pyg = GCN(
        num_features=num_features,
        hidden_dim=hidden_dim,
        num_classes=num_classes,
        num_layers=num_layers,
        dropout=0.0,
        use_custom_kernel=False
    ).to(device)
    
    model_custom.copy_weights_to_pyg(model_pyg)
    model_custom.eval()
    model_pyg.eval()
    
    with torch.no_grad():
        output_custom = model_custom(batch)
        output_pyg = model_pyg(batch)
    
    diff = torch.abs(output_custom - output_pyg).max().item()
    relative_diff = diff / (torch.abs(output_pyg).max().item() + 1e-8)
    
    print(f"\nOutput shapes:")
    print(f"  Custom kernel: {output_custom.shape}")
    print(f"  PyG baseline: {output_pyg.shape}")
    print(f"\nMax absolute difference: {diff:.2e}")
    print(f"Max relative difference: {relative_diff:.2e}")
    
    # Use relative tolerance for better comparison across different scales
    # Small differences are expected due to different computation order and floating-point precision
    tolerance = 2e-2  # 2% relative tolerance
    if relative_diff < tolerance:
        print(f"\n✓ PASSED: Outputs match within tolerance (relative diff < {tolerance})")
        return True
    else:
        print(f"\n✗ FAILED: Outputs differ by {relative_diff:.2e} (tolerance: {tolerance})")
        print(f"  Custom output: {output_custom.flatten()[:5].cpu().numpy()}")
        print(f"  PyG output: {output_pyg.flatten()[:5].cpu().numpy()}")
        return False


def test_backward_pass():
    """Test that gradients flow correctly."""
    print("\n" + "=" * 80)
    print("Testing Backward Pass")
    print("=" * 80)
    
    graph = create_dummy_graph(num_nodes=8, num_features=6)
    batch = batch_graphs([graph])
    
    if torch.cuda.is_available():
        batch = batch._replace(
            x=batch.x.cuda(),
            edge_index=batch.edge_index.cuda(),
            batch=batch.batch.cuda(),
            y=batch.y.cuda()
        )
        device = 'cuda'
    else:
        device = 'cpu'
    
    model = GCN(
        num_features=6,
        hidden_dim=12,
        num_classes=1,
        num_layers=2,
        dropout=0.0,
        use_custom_kernel=True
    ).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    
    # Store initial weights
    initial_weights = []
    if hasattr(model, 'weights'):
        for w in model.weights:
            initial_weights.append(w.clone().detach())
    
    output = model(batch)
    loss = output.sum()
    
    optimizer.zero_grad()
    loss.backward()
    
    # Check gradients exist
    has_gradients = True
    for name, param in model.named_parameters():
        if param.grad is None or param.grad.abs().sum() == 0:
            print(f"  Missing gradient for {name}")
            has_gradients = False
    
    optimizer.step()
    
    # Check weights changed
    weights_changed = False
    if hasattr(model, 'weights'):
        for w_initial, w_current in zip(initial_weights, model.weights):
            if (w_initial - w_current).abs().max().item() > 1e-6:
                weights_changed = True
                break
    
    print(f"\nAll parameters have gradients: {has_gradients}")
    print(f"Weights updated: {weights_changed}")
    
    if has_gradients and weights_changed:
        print(f"\n✓ PASSED: Backward pass works correctly")
        return True
    else:
        print(f"\n✗ FAILED: Backward pass has issues")
        return False


def test_multi_graph_batch():
    """Test that batching multiple graphs works correctly."""
    print("\n" + "=" * 80)
    print("Testing Multi-Graph Batching")
    print("=" * 80)
    
    # Create multiple graphs of different sizes
    graphs = [
        create_dummy_graph(num_nodes=5, num_features=8, num_edges=10, seed=1),
        create_dummy_graph(num_nodes=8, num_features=8, num_edges=15, seed=2),
        create_dummy_graph(num_nodes=3, num_features=8, num_edges=6, seed=3),
    ]
    
    batch = batch_graphs(graphs)
    
    if torch.cuda.is_available():
        batch = batch._replace(
            x=batch.x.cuda(),
            edge_index=batch.edge_index.cuda(),
            batch=batch.batch.cuda(),
            y=batch.y.cuda()
        )
        device = 'cuda'
    else:
        device = 'cpu'
    
    model = GCN(
        num_features=8,
        hidden_dim=16,
        num_classes=1,
        num_layers=3,
        dropout=0.0,
        use_custom_kernel=True
    ).to(device)
    
    model.eval()
    
    with torch.no_grad():
        output = model(batch)
    
    # Check output shape
    expected_shape = (3, 1)  # 3 graphs, 1 class
    
    print(f"\nBatch info:")
    print(f"  Number of graphs: {batch.num_graphs}")
    print(f"  Total nodes: {batch.x.size(0)}")
    print(f"  Total edges: {batch.edge_index.size(1)}")
    print(f"\nOutput shape: {output.shape}")
    print(f"Expected shape: {expected_shape}")
    
    if output.shape == expected_shape:
        print(f"\n✓ PASSED: Multi-graph batching works correctly")
        return True
    else:
        print(f"\n✗ FAILED: Output shape mismatch")
        return False


def run_all_tests():
    """Run all correctness tests."""
    print("\n" + "=" * 80)
    print("RUNNING CORRECTNESS TESTS")
    print("=" * 80)
    
    tests = [
        ("Forward Pass", test_forward_pass_correctness),
        ("Backward Pass", test_backward_pass),
        ("Multi-Graph Batch", test_multi_graph_batch),
    ]
    
    results = {}
    for name, test_fn in tests:
        try:
            results[name] = test_fn()
        except Exception as e:
            print(f"\n✗ {name} FAILED with exception:")
            import traceback
            traceback.print_exc()
            results[name] = False
    
    print("\n" + "=" * 80)
    print("TEST SUMMARY")
    print("=" * 80)
    for name, passed in results.items():
        status = "✓ PASSED" if passed else "✗ FAILED"
        print(f"{name:20s}: {status}")
    
    print("=" * 80)
    return all(results.values())


if __name__ == '__main__':
    success = run_all_tests()
    sys.exit(0 if success else 1)