import torch
from torch.utils.data import DataLoader, Dataset
from torch_geometric.datasets import QM9, ZINC
import os
from collections import namedtuple

# Named tuple for batched graph data (removed CSR structures)
BatchedGraph = namedtuple('BatchedGraph', [
    'x', 'edge_index', 'batch', 'y', 'num_graphs'
])


class GraphDataset(Dataset):
    """Simple dataset wrapper for graph data."""
    
    def __init__(self, graphs):
        self.graphs = graphs
    
    def __len__(self):
        return len(self.graphs)
    
    def __getitem__(self, idx):
        return self.graphs[idx]


def batch_graphs(graph_list):
    """
    Batch multiple graphs WITHOUT normalization.
    Normalization will be done in the forward pass.
    
    Args:
        graph_list: List of graph dictionaries
    
    Returns:
        BatchedGraph with raw edges (no normalization, no self-loops added)
    """
    if len(graph_list) == 0:
        raise ValueError("Cannot batch empty graph list")
    
    # Collect all node features
    x_list = []
    edge_index_list = []
    batch_list = []
    y_list = []
    
    node_offset = 0
    
    for graph_id, graph in enumerate(graph_list):
        num_nodes = graph['num_nodes']
        
        # Add node features
        x_list.append(graph['x'])
        
        # Get edges for this graph (raw, no normalization)
        edge_index = graph['edge_index']
        
        # Offset for batching
        edge_index = edge_index + node_offset
        edge_index_list.append(edge_index)
        
        # Batch assignment
        batch_list.append(torch.full((num_nodes,), graph_id, dtype=torch.long))
        
        # Label
        y = graph['y']
        if isinstance(y, (int, float)):
            y = torch.tensor([y], dtype=torch.float32)
        elif len(y.shape) == 0:
            y = y.unsqueeze(0)
        y_list.append(y)
        
        node_offset += num_nodes
    
    # Concatenate all data
    x = torch.cat(x_list, dim=0)
    edge_index = torch.cat(edge_index_list, dim=1)
    batch = torch.cat(batch_list, dim=0)
    y = torch.cat(y_list, dim=0)
    num_graphs = len(graph_list)
    
    return BatchedGraph(
        x=x,
        edge_index=edge_index,
        batch=batch,
        y=y,
        num_graphs=num_graphs
    )


def load_qm9(root='./data', target_property=7):
    """
    Load QM9 molecular dataset.
    
    Args:
        root: Root directory for data storage
        target_property: Index of target property to predict (7 = HOMO-LUMO gap)
    
    Returns:
        List of graph dictionaries
    """
    print(f"Loading QM9 dataset from {root}...")
    dataset = QM9(root=root)
    
    graphs = []
    for data in dataset:
        graph = {
            'x': data.x.float(),
            'edge_index': data.edge_index.long(),
            'y': data.y[0, target_property].float(),
            'num_nodes': data.x.size(0)
        }
        graphs.append(graph)
    
    print(f"Loaded {len(graphs)} molecules from QM9")
    return graphs


def load_zinc(root='./data', subset=True):
    """
    Load ZINC molecular dataset.
    
    Args:
        root: Root directory for data storage
        subset: If True, use 12K subset; if False, use full 250K
    
    Returns:
        Tuple of (train_graphs, val_graphs, test_graphs)
    """
    subset=False
    print(f"Loading ZINC dataset ({'subset' if subset else 'full'}) from {root}...")
    
    train_dataset = ZINC(root=root, subset=subset, split='train')
    val_dataset = ZINC(root=root, subset=subset, split='val')
    test_dataset = ZINC(root=root, subset=subset, split='test')
    
    def convert_dataset(dataset):
        graphs = []
        for data in dataset:
            # ZINC x is atom type indices [num_atoms, 1]
            # Convert to one-hot encoding with 28 atom types
            if data.x.dim() == 1:
                x = data.x.long()
            else:
                x = data.x.squeeze(-1).long()
            
            # One-hot encode (28 atom types in ZINC)
            num_atoms = x.size(0)
            x_onehot = torch.zeros(num_atoms, 28)
            x_onehot.scatter_(1, x.unsqueeze(-1), 1.0)
            
            graph = {
                'x': x_onehot,  # Now [num_atoms, 28]
                'edge_index': data.edge_index.long(),
                'y': data.y.float(),
                'num_nodes': num_atoms
            }
            graphs.append(graph)
        return graphs
    
    train_graphs = convert_dataset(train_dataset)
    val_graphs = convert_dataset(val_dataset)
    test_graphs = convert_dataset(test_dataset)
    
    print(f"Loaded ZINC: {len(train_graphs)} train, {len(val_graphs)} val, {len(test_graphs)} test")
    return train_graphs, val_graphs, test_graphs


def create_dataloader(graphs, batch_size, shuffle=True, num_workers=0):
    """Create DataLoader with custom batching for graphs."""
    dataset = GraphDataset(graphs)
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=batch_graphs,
        pin_memory=True
    )


def split_dataset(graphs, train_ratio=0.8, val_ratio=0.1, seed=42):
    """Split graphs into train/val/test sets."""
    torch.manual_seed(seed)
    
    n = len(graphs)
    indices = torch.randperm(n).tolist()
    
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    
    train_indices = indices[:n_train]
    val_indices = indices[n_train:n_train + n_val]
    test_indices = indices[n_train + n_val:]
    
    train_graphs = [graphs[i] for i in train_indices]
    val_graphs = [graphs[i] for i in val_indices]
    test_graphs = [graphs[i] for i in test_indices]
    
    return train_graphs, val_graphs, test_graphs