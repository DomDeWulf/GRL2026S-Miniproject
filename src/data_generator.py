import torch
from torch_geometric.data import Data, Dataset

def generate_tree_sample(depth, num_keys=4):
    """
    Generates a single Tree-NeighborMatch sample.
    - Graph is a binary tree of depth 'depth'.
    - Total nodes: 2^(depth+1) - 1.
    - Edges are directed child-to-parent (bottom-up information flow).
    - Leaf nodes have keys from {0, ..., num_keys-1} and binary values from {0, 1}.
    - Exactly one target leaf has target_key.
    - The root node has target_key as its query key.
    - Feature dimension: num_keys + 2.
    """
    num_nodes = (2 ** (depth + 1)) - 1
    
    # Bottom-up edges: child to parent
    edge_sources = []
    edge_targets = []
    for i in range(2 ** depth - 1):
        edge_sources.append(2 * i + 1)
        edge_targets.append(i)
        edge_sources.append(2 * i + 2)
        edge_targets.append(i)
        
    edge_index = torch.tensor([edge_sources, edge_targets], dtype=torch.long)
    
    # Leaf nodes are indices from 2^depth - 1 to 2^(depth+1) - 2
    leaf_start = 2 ** depth - 1
    leaf_end = num_nodes
    num_leaves = leaf_end - leaf_start
    
    # Choose target key and target leaf
    target_key = torch.randint(0, num_keys, (1,)).item()
    target_leaf_idx = torch.randint(leaf_start, leaf_end, (1,)).item()
    
    # Set keys for leaves
    leaf_keys = torch.randint(0, num_keys, (num_leaves,))
    leaf_keys[target_leaf_idx - leaf_start] = target_key
    
    # Ensure no other leaf has target_key (to prevent ambiguity)
    other_keys = [k for k in range(num_keys) if k != target_key]
    for i in range(num_leaves):
        if i != (target_leaf_idx - leaf_start) and leaf_keys[i] == target_key:
            leaf_keys[i] = other_keys[torch.randint(0, len(other_keys), (1,)).item()]
            
    # Set random binary values for leaves
    leaf_values = torch.randint(0, 2, (num_leaves,))
    target_value = leaf_values[target_leaf_idx - leaf_start].item()
    
    # Feature matrix x: shape (num_nodes, num_keys + 2)
    # Col 0 to num_keys-1: One-hot key
    # Col num_keys to num_keys+1: One-hot value
    x = torch.zeros((num_nodes, num_keys + 2), dtype=torch.float)
    
    # Root (index 0) query key
    x[0, target_key] = 1.0
    
    # Leaves
    for i, node_idx in enumerate(range(leaf_start, leaf_end)):
        k = leaf_keys[i]
        v = leaf_values[i]
        x[node_idx, k] = 1.0
        x[node_idx, num_keys + v] = 1.0
        
    y = torch.tensor([target_value], dtype=torch.long)
    
    data = Data(x=x, edge_index=edge_index, y=y)
    data.target_leaf_idx = target_leaf_idx
    data.root_idx = 0
    data.depth = depth
    
    return data

class TreeNeighborMatchDataset(Dataset):
    def __init__(self, num_samples, depth, num_keys=4):
        super().__init__()
        self.samples = [generate_tree_sample(depth, num_keys) for _ in range(num_samples)]
        
    def len(self):
        return len(self.samples)
        
    def get(self, idx):
        return self.samples[idx]

if __name__ == "__main__":
    # Test sample generation
    data = generate_tree_sample(depth=3)
    print("Generated Tree Sample (Depth 3):")
    print(f"Num Nodes: {data.num_nodes}")
    print(f"Edge Index shape: {data.edge_index.shape}")
    print(f"Features x shape: {data.x.shape}")
    print(f"Root features: {data.x[0]}")
    print(f"Target Leaf index: {data.target_leaf_idx}")
    print(f"Target Leaf features: {data.x[data.target_leaf_idx]}")
    print(f"Label y: {data.y}")
