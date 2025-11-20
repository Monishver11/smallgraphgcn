import torch
import sys
import os
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.gcn_layer import GCN
from utils.data_loader import load_qm9, create_dataloader


def profile_model(use_custom, batch_size=128, num_layers=8, hidden_dim=32, num_iterations=50):
    """Profile a single model configuration."""
    
    device = 'cuda'
    
    # Load dataset
    graphs = load_qm9(root='./data')[:1000]
    test_loader = create_dataloader(graphs, batch_size=batch_size, shuffle=False)
    
    batch = next(iter(test_loader))
    batch = batch._replace(
        x=batch.x.to(device),
        edge_index=batch.edge_index.to(device),
        batch=batch.batch.to(device),
        y=batch.y.to(device)
    )
    
    # Create model
    model = GCN(
        num_features=11,
        hidden_dim=hidden_dim,
        num_classes=1,
        num_layers=num_layers,
        dropout=0.0,
        use_custom_kernel=use_custom
    ).to(device)
    
    criterion = torch.nn.MSELoss()
    
    # Warmup (outside profiled region)
    model.train()
    for _ in range(10):
        model.zero_grad()
        output = model(batch)
        loss = criterion(output.squeeze(), batch.y)
        loss.backward()
    
    torch.cuda.synchronize()
    
    # Profiled region
    torch.cuda.nvtx.range_push(f"{'Custom' if use_custom else 'PyG'}_Training")
    
    for i in range(num_iterations):
        torch.cuda.nvtx.range_push(f"Iteration_{i}")
        
        model.zero_grad()
        
        torch.cuda.nvtx.range_push("Forward")
        output = model(batch)
        loss = criterion(output.squeeze(), batch.y)
        torch.cuda.nvtx.range_pop()
        
        torch.cuda.nvtx.range_push("Backward")
        loss.backward()
        torch.cuda.nvtx.range_pop()
        
        torch.cuda.nvtx.range_pop()  # Iteration
    
    torch.cuda.nvtx.range_pop()  # Training
    torch.cuda.synchronize()
    
    print(f"Profiling complete for {'Custom Kernel' if use_custom else 'PyG GCNConv'}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Profile GCN kernels')
    parser.add_argument('--kernel', type=str, required=True, choices=['custom', 'pyg'],
                        help='Which kernel to profile')
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--num-layers', type=int, default=8)
    parser.add_argument('--hidden-dim', type=int, default=32)
    parser.add_argument('--iterations', type=int, default=50)
    
    args = parser.parse_args()
    
    use_custom = args.kernel == 'custom'
    
    profile_model(
        use_custom=use_custom,
        batch_size=args.batch_size,
        num_layers=args.num_layers,
        hidden_dim=args.hidden_dim,
        num_iterations=args.iterations
    )