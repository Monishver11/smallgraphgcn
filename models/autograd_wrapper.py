import torch
from torch.autograd import Function
import gcn_custom_kernel


def add_self_loops_and_normalize(edge_index, num_nodes):
    """
    Add self-loops and apply PyG-style symmetric normalization: D^{-1/2}(A+I)D^{-1/2}
    
    This is done in the forward pass to match PyG behavior.
    
    Args:
        edge_index: [2, num_edges] tensor
        num_nodes: number of nodes
        
    Returns:
        Tuple of (normalized_edge_index, normalized_edge_weight)
    """
    device = edge_index.device
    dtype = edge_index.dtype
    
    # Create edge weights of ones
    edge_weight = torch.ones(edge_index.size(1), dtype=torch.float32, device=device)
    
    # Add self-loops: (i, i) for all nodes
    self_loop_edges = torch.arange(num_nodes, dtype=dtype, device=device)
    self_loop_edges = torch.stack([self_loop_edges, self_loop_edges], dim=0)
    self_loop_weights = torch.ones(num_nodes, dtype=torch.float32, device=device)
    
    # Concatenate with existing edges
    edge_index = torch.cat([edge_index, self_loop_edges], dim=1)
    edge_weight = torch.cat([edge_weight, self_loop_weights], dim=0)
    
    row, col = edge_index[0], edge_index[1]
    
    # PyG GCNConv computes degree based on the target node (col/destination)
    # This is the in-degree, which for message passing represents how many 
    # messages each node receives
    deg = torch.zeros(num_nodes, dtype=torch.float32, device=device)
    deg.scatter_add_(0, col, edge_weight)
    
    # Compute D^{-1/2}
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt.masked_fill_(deg_inv_sqrt == float('inf'), 0)
    
    # Normalize: edge_weight_normalized = D^{-1/2}[src] * edge_weight * D^{-1/2}[dst]
    edge_weight_normalized = deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]
    
    return edge_index, edge_weight_normalized


class GCNMultiLayerFunction(Function):
    @staticmethod
    def forward(ctx, x, edge_index, batch, num_graphs, *params):
        num_params = len(params)
        num_layers = num_params // 2
        weights = list(params[:num_layers])
        biases = list(params[num_layers:])
        
        x = x.contiguous()
        edge_index = edge_index.contiguous()
        batch = batch.to(torch.int32).contiguous()
        
        # Compute normalization in forward pass (matching PyG behavior)
        num_nodes = x.size(0)
        edge_index_norm, edge_weight_norm = add_self_loops_and_normalize(edge_index, num_nodes)
        
        edge_index_norm = edge_index_norm.contiguous()
        edge_weight_norm = edge_weight_norm.contiguous()
        
        weights = [w.contiguous() for w in weights]
        biases = [b.contiguous() for b in biases]
        
        output = gcn_custom_kernel.forward(
            x, edge_index_norm, edge_weight_norm, batch,
            weights, biases, num_graphs
        )
        
        # Save for backward (save normalized edges for backward pass)
        ctx.save_for_backward(x, edge_index_norm, edge_weight_norm, *params)
        ctx.num_graphs = num_graphs
        ctx.num_layers = num_layers
        
        return output
    
    @staticmethod
    def backward(ctx, grad_output):
        saved_tensors = ctx.saved_tensors
        num_layers = ctx.num_layers
        
        x = saved_tensors[0]
        edge_index = saved_tensors[1]
        edge_weight = saved_tensors[2]
        params = saved_tensors[3:]
        
        weights = list(params[:num_layers])
        biases = list(params[num_layers:])
        
        edge_src = edge_index[0]
        edge_dst = edge_index[1]
        num_nodes = x.size(0)
        
        # Recompute forward (still needed for grad_weight)
        activations = [x]
        aggregated_list = []
        current = x
        
        for layer_idx in range(num_layers):
            weight = weights[layer_idx]
            bias = biases[layer_idx]
            apply_relu = (layer_idx < num_layers - 1)
            
            # Aggregation
            src_features = current.index_select(0, edge_src)
            weighted_messages = src_features * edge_weight.unsqueeze(-1)
            
            aggregated = torch.zeros(
                current.size(0), current.size(1),
                device=current.device, dtype=current.dtype
            )
            aggregated.scatter_add_(0, 
                edge_dst.unsqueeze(-1).expand_as(weighted_messages),
                weighted_messages
            )
            aggregated_list.append(aggregated)
            
            current = aggregated @ weight + bias
            if apply_relu:
                current = torch.relu(current)
            
            activations.append(current)
        
        # Backward through layers
        grad_weights = []
        grad_biases = []
        grad_current = grad_output
        
        for layer_idx in range(num_layers - 1, -1, -1):
            weight = weights[layer_idx]
            output_activation = activations[layer_idx + 1]
            aggregated = aggregated_list[layer_idx]
            apply_relu = (layer_idx < num_layers - 1)
            
            # Gradient through ReLU
            if apply_relu:
                grad_current = grad_current * (output_activation > 0)
            
            # Gradient w.r.t. bias
            grad_bias = grad_current.sum(0)
            grad_biases.insert(0, grad_bias)
            
            # Gradient w.r.t. weight
            grad_weight = aggregated.t() @ grad_current
            grad_weights.insert(0, grad_weight)
            
            # Gradient w.r.t. input (CUDA reverse aggregation)
            grad_aggregated = grad_current @ weight.t()
            
            # Use custom CUDA kernel instead of scatter_add_
            grad_input = gcn_custom_kernel.reverse_aggregate(
                grad_aggregated.contiguous(),
                edge_index,
                edge_weight,
                num_nodes
            )
            
            grad_current = grad_input
        
        # Return gradients: x, edge_index, batch, num_graphs, *weights, *biases
        return (grad_current, None, None, None, *grad_weights, *grad_biases)


def gcn_multi_layer_forward(x, edge_index, batch, weights, biases, num_graphs):
    return GCNMultiLayerFunction.apply(
        x, edge_index, batch, num_graphs,
        *weights, *biases
    )