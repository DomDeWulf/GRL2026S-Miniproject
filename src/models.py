import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool, global_add_pool

class GCN(nn.Module):
    def __init__(self, input_dim: int, hid_dim: int, n_classes: int, n_layers: int, dropout_ratio: float = 0.3):
        super(GCN, self).__init__()
        self.n_layers = n_layers
        self.dropout_ratio = dropout_ratio
        
        if n_layers == 0:
            self.classifier = nn.Linear(input_dim, n_classes)
        else:
            self.convs = nn.ModuleList()
            # First layer
            self.convs.append(GCNConv(input_dim, hid_dim))
            # Intermediate layers
            for _ in range(n_layers - 1):
                self.convs.append(GCNConv(hid_dim, hid_dim))
            # Final classifier
            self.classifier = nn.Linear(hid_dim, n_classes)
            
    def generate_node_embeddings(self, x, edge_index):
        if self.n_layers == 0:
            return x
        
        h = x
        for i in range(self.n_layers):
            h = self.convs[i](h, edge_index)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout_ratio, training=self.training)
        return h
        
    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, getattr(data, 'batch', None)
        h = self.generate_node_embeddings(x, edge_index)
        
        # If batch is None (unbatched graph), pool over all nodes, otherwise pool per graph
        if batch is None:
            # For node classification (Cora / Tree-NeighborMatch root prediction),
            # we want the representation of specific nodes (e.g. root node at index 0)
            # rather than pooling the entire graph.
            # Let's check: Cora is node classification (return H directly).
            # Tree-NeighborMatch: we evaluate root prediction (return H[root_idx]).
            # To handle both general GNN classification and specific node targets:
            # If the task is Cora, it's node classification, so we return H.
            # If the task has data.y of size [1] (Tree-NeighborMatch sample), we return self.classifier(H[data.root_idx])
            # Let's write a flexible forward pass:
            # If data has 'target_leaf_idx', it is Tree-NeighborMatch, so return logits for root node (index 0)
            if hasattr(data, 'target_leaf_idx'):
                root_idx = getattr(data, 'root_idx', 0)
                logits = self.classifier(h[root_idx])
                return logits.unsqueeze(0) if logits.dim() == 1 else logits
            else:
                return self.classifier(h)
        else:
            # Batched data (e.g. during Tree-NeighborMatch training with batch_size > 1)
            # Find the root node index for each graph in the batch.
            # In our Tree-NeighborMatch batch: root node of each graph is the first node of that graph.
            # Since batch is sorted, we can find the indices where graph index changes:
            diff = torch.cat([torch.tensor([1], device=batch.device), batch[1:] - batch[:-1]])
            root_indices = torch.where(diff > 0)[0]
            
            h_roots = h[root_indices]
            return self.classifier(h_roots)

class SkipGCN(nn.Module):
    def __init__(self, input_dim: int, hid_dim: int, n_classes: int, n_layers: int, dropout_ratio: float = 0.3):
        super(SkipGCN, self).__init__()
        self.n_layers = n_layers
        self.dropout_ratio = dropout_ratio
        
        if n_layers == 0:
            self.classifier = nn.Linear(input_dim, n_classes)
        else:
            self.convs = nn.ModuleList()
            # First layer maps input_dim to hid_dim
            self.convs.append(GCNConv(input_dim, hid_dim))
            # Intermediate layers
            for _ in range(n_layers - 1):
                self.convs.append(GCNConv(hid_dim, hid_dim))
            # Linear projection if input_dim != hid_dim for the first residual connection
            self.proj = nn.Linear(input_dim, hid_dim) if input_dim != hid_dim else nn.Identity()
            self.classifier = nn.Linear(hid_dim, n_classes)
            
    def generate_node_embeddings(self, x, edge_index):
        if self.n_layers == 0:
            return x
            
        h = x
        for i in range(self.n_layers):
            h_prev = h
            h = self.convs[i](h, edge_index)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout_ratio, training=self.training)
            
            # Apply residual connection
            if i == 0:
                h = h + self.proj(h_prev)
            else:
                h = h + h_prev
        return h
        
    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, getattr(data, 'batch', None)
        h = self.generate_node_embeddings(x, edge_index)
        
        if batch is None:
            if hasattr(data, 'target_leaf_idx'):
                root_idx = getattr(data, 'root_idx', 0)
                logits = self.classifier(h[root_idx])
                return logits.unsqueeze(0) if logits.dim() == 1 else logits
            else:
                return self.classifier(h)
        else:
            diff = torch.cat([torch.tensor([1], device=batch.device), batch[1:] - batch[:-1]])
            root_indices = torch.where(diff > 0)[0]
            h_roots = h[root_indices]
            return self.classifier(h_roots)

class JumpKnowGCN(nn.Module):
    def __init__(self, input_dim: int, hid_dim: int, n_classes: int, n_layers: int, dropout_ratio: float = 0.3):
        super(JumpKnowGCN, self).__init__()
        self.n_layers = n_layers
        self.dropout_ratio = dropout_ratio
        
        if n_layers == 0:
            self.classifier = nn.Linear(input_dim, n_classes)
        else:
            self.convs = nn.ModuleList()
            self.convs.append(GCNConv(input_dim, hid_dim))
            for _ in range(n_layers - 1):
                self.convs.append(GCNConv(hid_dim, hid_dim))
            
            # First layer input projection to match dimensions in JK concatenation
            self.proj_in = nn.Linear(input_dim, hid_dim)
            
            # Final classifier takes concatenated representations: hid_dim * (n_layers + 1)
            # (+ 1 is for the projected input layer)
            self.classifier = nn.Linear(hid_dim * (n_layers + 1), n_classes)
            
    def generate_node_embeddings(self, x, edge_index):
        if self.n_layers == 0:
            return x
            
        # Collect representations from all layers
        layer_reps = []
        
        # Project input to match hidden size
        h = x
        layer_reps.append(F.relu(self.proj_in(h)))
        
        for i in range(self.n_layers):
            h = self.convs[i](h, edge_index)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout_ratio, training=self.training)
            layer_reps.append(h)
            
        # Concatenate intermediate representations along feature dimension
        h_jk = torch.cat(layer_reps, dim=-1)
        return h_jk
        
    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, getattr(data, 'batch', None)
        h = self.generate_node_embeddings(x, edge_index)
        
        if batch is None:
            if hasattr(data, 'target_leaf_idx'):
                root_idx = getattr(data, 'root_idx', 0)
                logits = self.classifier(h[root_idx])
                return logits.unsqueeze(0) if logits.dim() == 1 else logits
            else:
                return self.classifier(h)
        else:
            diff = torch.cat([torch.tensor([1], device=batch.device), batch[1:] - batch[:-1]])
            root_indices = torch.where(diff > 0)[0]
            h_roots = h[root_indices]
            return self.classifier(h_roots)

class GlobalAttentionLayer(nn.Module):
    def __init__(self, dim, num_heads=4, dropout=0.1):
        super().__init__()
        self.mha = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        
        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(dim, 2 * dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(2 * dim, dim)
        )
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, batch=None):
        # x shape: (N, D) where N is total nodes in the batch
        if batch is None:
            num_graphs = 1
            num_nodes_per_graph = x.size(0)
        else:
            # batch is a 1D tensor [0, 0, ..., 1, 1, ...]
            # We find the number of graphs in the batch
            num_graphs = batch.max().item() + 1
            num_nodes_per_graph = x.size(0) // num_graphs
            
        # Reshape to (num_graphs, num_nodes_per_graph, D)
        # This prevents cross-graph attention natively and reduces complexity from O((N*B)^2) to O(B * N^2)
        x_seq = x.reshape(num_graphs, num_nodes_per_graph, -1)
        
        # MultiheadAttention with batch_first=True
        attn_out, _ = self.mha(x_seq, x_seq, x_seq)
        
        # Reshape back to (N, D)
        attn_out = attn_out.reshape(x.size(0), -1)
        
        # Residual + Norm 1
        x = self.norm1(x + self.dropout(attn_out))
        
        # Feed-forward + Residual + Norm 2
        ffn_out = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_out))
        return x

class GraphTransformer(nn.Module):
    def __init__(self, input_dim: int, hid_dim: int, n_classes: int, n_layers: int, dropout_ratio: float = 0.1, num_heads: int = 4):
        super(GraphTransformer, self).__init__()
        self.n_layers = n_layers
        
        # Input projection
        self.proj_in = nn.Linear(input_dim, hid_dim)
        
        if n_layers == 0:
            self.classifier = nn.Linear(input_dim, n_classes)
        else:
            self.layers = nn.ModuleList()
            for _ in range(n_layers):
                self.layers.append(GlobalAttentionLayer(hid_dim, num_heads=num_heads, dropout=dropout_ratio))
            self.classifier = nn.Linear(hid_dim, n_classes)
            
    def generate_node_embeddings(self, x, edge_index=None, batch=None):
        # For GraphTransformer, edge_index is unused since attention is fully global
        if self.n_layers == 0:
            return x
            
        h = self.proj_in(x)
        for i in range(self.n_layers):
            h = self.layers[i](h, batch)
        return h
        
    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, getattr(data, 'batch', None)
        h = self.generate_node_embeddings(x, edge_index, batch)
        
        if batch is None:
            if hasattr(data, 'target_leaf_idx'):
                root_idx = getattr(data, 'root_idx', 0)
                logits = self.classifier(h[root_idx])
                return logits.unsqueeze(0) if logits.dim() == 1 else logits
            else:
                return self.classifier(h)
        else:
            diff = torch.cat([torch.tensor([1], device=batch.device), batch[1:] - batch[:-1]])
            root_indices = torch.where(diff > 0)[0]
            h_roots = h[root_indices]
            return self.classifier(h_roots)
