import torch

def compute_dirichlet_energy(x, edge_index):
    """
    Computes the Dirichlet energy of the node representations x.
    E_D(H) = (1 / |V|) * sum_{(u,v) in E} ||h_u - h_v||_2^2
    - x: node representations of shape (num_nodes, hidden_dim)
    - edge_index: edge indices of shape (2, num_edges)
    """
    if x.size(0) == 0:
        return torch.tensor(0.0, device=x.device)
    
    row, col = edge_index
    # Difference between connected nodes
    diff = x[row] - x[col]
    # Sum of squared differences across features, summed over all edges
    edge_diff_sq = torch.sum(diff ** 2)
    # Normalize by total number of nodes
    energy = edge_diff_sq / x.size(0)
    return energy

def compute_jacobian_sensitivity(model, data, device):
    """
    Computes the Frobenius norm of the Jacobian of the root node's representation
    with respect to the target leaf node's input features.
    J(u, v) = || d(h_root) / d(x_leaf) ||_F
    - model: a trained GNN model that implements `generate_node_embeddings(x, edge_index)`
    - data: a single PyG Data object (unbatched) representing a tree graph
    - device: torch device
    """
    model.eval()
    data = data.to(device)
    
    # We must clone data.x and set requires_grad to True
    x_input = data.x.clone().detach().requires_grad_(True)
    
    # Forward pass to get node embeddings (before the classification head)
    # The models are expected to implement `generate_node_embeddings(x, edge_index)`
    H = model.generate_node_embeddings(x_input, data.edge_index)
    
    root_idx = getattr(data, 'root_idx', 0)
    leaf_idx = getattr(data, 'target_leaf_idx', None)
    if leaf_idx is None:
        raise ValueError("The data object must contain 'target_leaf_idx' attribute.")
        
    h_root = H[root_idx] # Shape: (hidden_dim,)
    hidden_dim = h_root.size(0)
    
    sum_squares = 0.0
    
    # Compute the gradient of each dimension of the root embedding with respect to input features
    for i in range(hidden_dim):
        grad = torch.autograd.grad(
            outputs=h_root[i],
            inputs=x_input,
            grad_outputs=torch.ones_like(h_root[i]),
            retain_graph=True,
            create_graph=False,
            only_inputs=True
        )[0]
        # grad shape: (num_nodes, input_dim)
        # Extract gradient of leaf node features
        grad_leaf = grad[leaf_idx] # Shape: (input_dim,)
        sum_squares += torch.sum(grad_leaf ** 2)
        
    jacobian_norm = torch.sqrt(sum_squares)
    return jacobian_norm.item()
