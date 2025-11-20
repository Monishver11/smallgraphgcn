import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool
from .autograd_wrapper import gcn_multi_layer_forward


class GCN(nn.Module):
    """GCN with custom CUDA kernel or PyG GCNConv baseline."""
    
    def __init__(
        self,
        num_features,
        hidden_dim,
        num_classes,
        num_layers=3,
        dropout=0.5,
        use_custom_kernel=True
    ):
        super().__init__()
        self.num_features = num_features
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.num_layers = num_layers
        self.dropout = dropout
        self.use_custom_kernel = use_custom_kernel
        
        if use_custom_kernel:
            # Custom CUDA kernel parameters
            self.weights = nn.ParameterList()
            self.biases = nn.ParameterList()
            
            # First layer
            self.weights.append(nn.Parameter(torch.empty(num_features, hidden_dim)))
            self.biases.append(nn.Parameter(torch.empty(hidden_dim)))
            
            # Middle layers
            for _ in range(num_layers - 1):
                self.weights.append(nn.Parameter(torch.empty(hidden_dim, hidden_dim)))
                self.biases.append(nn.Parameter(torch.empty(hidden_dim)))
            
            for weight in self.weights:
                nn.init.xavier_uniform_(weight)
            for bias in self.biases:
                nn.init.zeros_(bias)
        else:
            # PyG GCNConv baseline
            self.convs = nn.ModuleList()
            self.convs.append(GCNConv(num_features, hidden_dim))
            for _ in range(num_layers - 1):
                self.convs.append(GCNConv(hidden_dim, hidden_dim))
        
        self.fc = nn.Linear(hidden_dim, num_classes)
    
    def forward(self, batch_data):
        """Forward pass with BatchedGraph."""
        x = batch_data.x
        edge_index = batch_data.edge_index
        batch = batch_data.batch
        num_graphs = batch_data.num_graphs
        
        if self.use_custom_kernel:
            # Custom CUDA kernel path
            x = gcn_multi_layer_forward(
                x, edge_index, batch,
                list(self.weights), list(self.biases),
                num_graphs
            )
            
            if self.training:
                x = F.dropout(x, p=self.dropout)
        else:
            # PyG GCNConv baseline
            for i, conv in enumerate(self.convs):
                x = conv(x, edge_index)
                
                # Apply ReLU for all layers except the last
                if i < len(self.convs) - 1:
                    x = F.relu(x)
                    if self.training:
                        x = F.dropout(x, p=self.dropout)
        
        # Global mean pooling
        graph_features = global_mean_pool(x, batch)
        
        # Classification
        output = self.fc(graph_features)
        return output
    
    def copy_weights_to_pyg(self, pyg_model):
        """
        Copy weights from custom kernel model to PyG model for comparison.
        
        Args:
            pyg_model: GCN model with use_custom_kernel=False
        """
        if not self.use_custom_kernel:
            raise ValueError("Source model must use custom kernel")
        if pyg_model.use_custom_kernel:
            raise ValueError("Target model must use PyG baseline")
        
        for i, (w_custom, b_custom) in enumerate(zip(self.weights, self.biases)):
            # PyG GCNConv stores weight as (out_features, in_features)
            # Our custom kernel stores weight as (in_features, out_features)
            pyg_model.convs[i].lin.weight.data.copy_(w_custom.data.t())
            if pyg_model.convs[i].bias is not None:
                pyg_model.convs[i].bias.data.copy_(b_custom.data)
        
        pyg_model.fc.weight.data.copy_(self.fc.weight.data)
        pyg_model.fc.bias.data.copy_(self.fc.bias.data)
    
    def copy_weights_from_pyg(self, pyg_model):
        """
        Copy weights from PyG model to custom kernel model for comparison.
        
        Args:
            pyg_model: GCN model with use_custom_kernel=False
        """
        if self.use_custom_kernel:
            raise ValueError("Target model must use custom kernel")
        if not pyg_model.use_custom_kernel:
            raise ValueError("Source model must use PyG baseline")
        
        for i, conv in enumerate(pyg_model.convs):
            # PyG GCNConv stores weight as (out_features, in_features)
            # Our custom kernel stores weight as (in_features, out_features)
            self.weights[i].data.copy_(conv.lin.weight.data.t())
            self.biases[i].data.copy_(conv.bias.data)
        
        self.fc.weight.data.copy_(pyg_model.fc.weight.data)
        self.fc.bias.data.copy_(pyg_model.fc.bias.data)