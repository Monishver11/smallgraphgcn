#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <torch/extension.h>
#include <vector>

// --- Configuration ---
#define MAX_FEATURES 128 // Increased to 128 to support hidden_dim 64 and future tests safely.
#define THREADS_PER_BLOCK 256
#define WARP_SIZE 32
// ---------------------

// Kernel 1: Edge-centric aggregation using atomicAdd
// Each thread processes one (edge, feature) pair.
__global__ void gcn_aggregate_edge_centric(
    const float* __restrict__ x_input,
    const int64_t* __restrict__ edge_src,
    const int64_t* __restrict__ edge_dst,
    const float* __restrict__ edge_weight,
    float* __restrict__ aggregated,
    int total_edges,
    int num_features,
    int input_stride
) {
    // Total work = total number of edge-feature pairs
    int total_work = total_edges * num_features;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total_work; idx += gridDim.x * blockDim.x) {
        
        int edge_idx = idx / num_features;
        int feat_idx = idx % num_features;
        
        int src = static_cast<int>(edge_src[edge_idx]);
        int dst = static_cast<int>(edge_dst[edge_idx]);
        float ew = edge_weight[edge_idx];
        
        // Read source feature (input_stride is crucial here)
        float src_feat = x_input[src * input_stride + feat_idx];
        float weighted_feat = ew * src_feat;
        
        // Atomic add to destination (handles multiple edges to same node)
        // Aggregated buffer has size (total_nodes * num_features)
        atomicAdd(&aggregated[dst * num_features + feat_idx], weighted_feat);
    }
}

// Kernel 2: Linear transform (Aggregated @ W + b)
__global__ void gcn_linear_transform_warp(
    const float* __restrict__ aggregated,
    const float* __restrict__ W,
    const float* __restrict__ b,
    float* __restrict__ output,
    int total_nodes,
    int in_features,
    int out_features,
    bool apply_relu,
    int output_stride
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_work = total_nodes * out_features;
    
    if (idx >= total_work) return;
    
    int node_idx = idx / out_features;
    int out_f = idx % out_features;
    
    float result = b[out_f];
    
    // Simple global memory access (correct and often fast due to L2 cache)
    for (int in_f = 0; in_f < in_features; in_f++) {
        float agg = aggregated[node_idx * in_features + in_f];
        float w = W[in_f * out_features + out_f];
        result += agg * w;
    }
    
    if (apply_relu && result < 0.0f) {
        result = 0.0f;
    }
    
    output[node_idx * output_stride + out_f] = result;
}

// Reverse aggregation for backward pass: grad_input = A^T @ grad_aggregated
__global__ void gcn_reverse_aggregate_kernel(
    const float* __restrict__ grad_aggregated,
    const int64_t* __restrict__ edge_src,
    const int64_t* __restrict__ edge_dst,
    const float* __restrict__ edge_weight,
    float* __restrict__ grad_input,
    int total_edges,
    int num_features,
    int input_stride,
    int output_stride
) {
    int total_work = total_edges * num_features;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total_work; idx += gridDim.x * blockDim.x) {
        int edge_idx = idx / num_features;
        int feat_idx = idx % num_features;
        
        // Reverse direction: dst becomes source, src becomes destination
        int src = static_cast<int>(edge_dst[edge_idx]);
        int dst = static_cast<int>(edge_src[edge_idx]);
        float ew = edge_weight[edge_idx];
        
        float grad = grad_aggregated[src * input_stride + feat_idx];
        atomicAdd(&grad_input[dst * output_stride + feat_idx], ew * grad);
    }
}

// Host launcher (removed unused parameters: node_edge_offsets, node_edge_list)
torch::Tensor gcn_multi_layer_forward(
    torch::Tensor x,
    torch::Tensor edge_index,
    torch::Tensor edge_weight,
    torch::Tensor batch,
    const std::vector<torch::Tensor>& weights,
    const std::vector<torch::Tensor>& biases,
    int num_graphs
) {
    TORCH_CHECK(x.is_cuda(), "x must be CUDA tensor");
    TORCH_CHECK(edge_index.size(0) == 2, "edge_index must be [2, E]");
    TORCH_CHECK(weights.size() == biases.size(), "weights/biases mismatch");
    
    x = x.contiguous();
    edge_index = edge_index.contiguous();
    edge_weight = edge_weight.contiguous();
    
    int total_nodes = static_cast<int>(x.size(0));
    int total_edges = static_cast<int>(edge_index.size(1));
    int num_layers = static_cast<int>(weights.size());
    int in_features = static_cast<int>(x.size(1));
    
    TORCH_CHECK(total_nodes > 0, "Invalid node count");
    TORCH_CHECK(num_layers >= 1, "Need at least one layer");
    TORCH_CHECK(in_features <= MAX_FEATURES, "Input features exceeds MAX_FEATURES (current: ", in_features, ", max: ", MAX_FEATURES, ")");
    
    auto edge_src = edge_index[0].contiguous();
    auto edge_dst = edge_index[1].contiguous();
    
    // Validate layer dimensions
    std::vector<int> layer_dims(num_layers + 1);
    layer_dims[0] = in_features;
    
    for (int i = 0; i < num_layers; i++) {
        TORCH_CHECK(weights[i].size(0) == layer_dims[i],
                    "Layer ", i, " weight in_features mismatch");
        layer_dims[i + 1] = static_cast<int>(weights[i].size(1));
        TORCH_CHECK(layer_dims[i + 1] <= MAX_FEATURES,
                    "Layer ", i, " out_features exceeds MAX_FEATURES (current: ", layer_dims[i + 1], ", max: ", MAX_FEATURES, ")");
    }
    
    // Buffers for ping-pong between layers
    auto current_features = x;
    int current_dim = in_features;
    int current_stride = in_features;
    
    for (int layer = 0; layer < num_layers; layer++) {
        int out_dim = layer_dims[layer + 1];
        bool apply_relu = (layer < num_layers - 1);
        
        // Allocate aggregation buffer (zeroed for atomic adds)
        auto aggregated = torch::zeros({total_nodes, current_dim}, x.options());
        
        // Allocate output buffer
        // Note: out_stride is set to MAX_FEATURES for all intermediate layers to prevent reallocations
        int out_stride = (layer == num_layers - 1) ? out_dim : MAX_FEATURES;
        auto layer_output = torch::empty({total_nodes, out_stride}, x.options());
        
        // === Kernel 1: Edge-centric aggregation (Aggregation) ===
        // total work is (total_edges * current_dim)
        int agg_work = total_edges * current_dim;
        int agg_blocks = (agg_work + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
        
        gcn_aggregate_edge_centric<<<agg_blocks, THREADS_PER_BLOCK>>>(
            current_features.data_ptr<float>(),
            edge_src.data_ptr<int64_t>(),
            edge_dst.data_ptr<int64_t>(),
            edge_weight.data_ptr<float>(),
            aggregated.data_ptr<float>(),
            total_edges,
            current_dim,
            current_stride
        );
        
        // === Kernel 2: Linear transform (Matmul) ===
        // total work is (total_nodes * out_dim)
        int lin_work = total_nodes * out_dim;
        int lin_blocks = (lin_work + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
        
        gcn_linear_transform_warp<<<lin_blocks, THREADS_PER_BLOCK>>>(
            aggregated.data_ptr<float>(),
            weights[layer].data_ptr<float>(),
            biases[layer].data_ptr<float>(),
            layer_output.data_ptr<float>(),
            total_nodes,
            current_dim,
            out_dim,
            apply_relu,
            out_stride
        );
        
        // Update for next layer
        current_features = layer_output;
        current_dim = out_dim;
        current_stride = out_stride;
    }
    
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "CUDA kernel failed: ", cudaGetErrorString(err));
    
    // Return final output with correct dimensions
    return current_features.narrow(1, 0, layer_dims[num_layers]).contiguous();
}

// Reverse aggregation host launcher for backward pass
torch::Tensor gcn_reverse_aggregate(
    torch::Tensor grad_aggregated,
    torch::Tensor edge_index,
    torch::Tensor edge_weight,
    int num_nodes
) {
    TORCH_CHECK(grad_aggregated.is_cuda(), "grad_aggregated must be CUDA tensor");
    TORCH_CHECK(edge_index.is_cuda(), "edge_index must be CUDA tensor");
    TORCH_CHECK(edge_weight.is_cuda(), "edge_weight must be CUDA tensor");
    
    grad_aggregated = grad_aggregated.contiguous();
    edge_index = edge_index.contiguous();
    edge_weight = edge_weight.contiguous();
    
    int total_edges = static_cast<int>(edge_index.size(1));
    int num_features = static_cast<int>(grad_aggregated.size(1));
    
    auto edge_src = edge_index[0].contiguous();
    auto edge_dst = edge_index[1].contiguous();
    
    // Output buffer (zeroed for atomic adds)
    auto grad_input = torch::zeros({num_nodes, num_features}, grad_aggregated.options());
    
    int total_work = total_edges * num_features;
    int num_blocks = (total_work + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    
    gcn_reverse_aggregate_kernel<<<num_blocks, THREADS_PER_BLOCK>>>(
        grad_aggregated.data_ptr<float>(),
        edge_src.data_ptr<int64_t>(),
        edge_dst.data_ptr<int64_t>(),
        edge_weight.data_ptr<float>(),
        grad_input.data_ptr<float>(),
        total_edges,
        num_features,
        num_features,  // input_stride
        num_features   // output_stride
    );
    
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "Reverse aggregate kernel failed: ", cudaGetErrorString(err));
    
    return grad_input;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &gcn_multi_layer_forward, "GCN edge-centric forward (CUDA)");
    m.def("reverse_aggregate", &gcn_reverse_aggregate, "GCN reverse aggregation for backward (CUDA)");
}
