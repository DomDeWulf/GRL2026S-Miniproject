import sys
import os
import torch
import torch.nn.functional as F
import pandas as pd
import matplotlib.pyplot as plt
from torch_geometric.datasets import Planetoid

# Ensure src folder is on path
sys.path.append(os.path.join(os.path.dirname(__file__), '../src'))
from models import GCN, SkipGCN, JumpKnowGCN
from metrics import compute_dirichlet_energy

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Running on device: {device}")

# Set random seed for reproducibility
torch.manual_seed(42)

# Load Cora dataset from parent directory Cora folder
cora_path = os.path.join(os.path.dirname(__file__), '../Cora')
dataset = Planetoid(root=cora_path, name='Cora')
data = dataset[0].to(device)

def train_eval_model(model_class, input_dim, hid_dim, n_classes, depth, epochs=200, lr=0.01, wd=5e-4):
    model = model_class(input_dim, hid_dim, n_classes, depth).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    
    best_val_acc = 0.0
    best_test_acc = 0.0
    
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        out = model(data)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()
        
        # Validation and testing
        model.eval()
        with torch.no_grad():
            logits = model(data)
            pred = logits.argmax(dim=-1)
            
            val_acc = (pred[data.val_mask] == data.y[data.val_mask]).float().mean().item()
            test_acc = (pred[data.test_mask] == data.y[data.test_mask]).float().mean().item()
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_test_acc = test_acc
                
    # Compute Dirichlet Energy of final layer representations H
    model.eval()
    with torch.no_grad():
        H = model.generate_node_embeddings(data.x, data.edge_index)
        energy = compute_dirichlet_energy(H, data.edge_index).item()
        
    return best_test_acc, energy

def run_experiment():
    depths = [2, 4, 8, 16, 24]
    models_to_test = {
        'GCN': GCN,
        'SkipGCN': SkipGCN,
        'JumpKnowGCN': JumpKnowGCN
    }
    
    input_dim = dataset.num_features
    hid_dim = 64
    n_classes = dataset.num_classes
    
    results = []
    
    for model_name, model_class in models_to_test.items():
        print(f"\n--- Testing Model: {model_name} ---")
        for depth in depths:
            print(f"Training depth L = {depth}...")
            test_acc, energy = train_eval_model(model_class, input_dim, hid_dim, n_classes, depth)
            print(f"Depth {depth} - Test Acc: {test_acc:.4f}, Dirichlet Energy: {energy:.6f}")
            results.append({
                'Model': model_name,
                'Depth': depth,
                'Test_Accuracy': test_acc,
                'Dirichlet_Energy': energy
            })
            
    df = pd.DataFrame(results)
    
    # Create plots directory if not exists
    plots_dir = os.path.join(os.path.dirname(__file__), '../plots')
    os.makedirs(plots_dir, exist_ok=True)
    
    # Save CSV
    csv_path = os.path.join(plots_dir, 'oversmoothing_results.csv')
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved to {csv_path}")
    
    # Style configuration for each model to handle overlaps and maintain consistency
    styles = {
        'GCN': {'marker': 'o', 'linestyle': '-', 'linewidth': 4, 'alpha': 0.8},
        'SkipGCN': {'marker': 's', 'linestyle': '--', 'linewidth': 2, 'alpha': 0.9},
        'JumpKnowGCN': {'marker': '^', 'linestyle': ':', 'linewidth': 2, 'alpha': 1.0}
    }
    
    # Plot Accuracy
    plt.figure(figsize=(8, 5))
    for model_name, style in styles.items():
        sub_df = df[df['Model'] == model_name]
        plt.plot(
            sub_df['Depth'], 
            sub_df['Test_Accuracy'] * 100, 
            marker=style['marker'], 
            linestyle=style['linestyle'],
            linewidth=style['linewidth'],
            alpha=style['alpha'],
            label=model_name
        )
    plt.xlabel('Model Depth (L)')
    plt.ylabel('Test Accuracy (%)')
    plt.title('Cora Node Classification: Accuracy vs. Depth')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(handlelength=3.5)
    acc_plot_path = os.path.join(plots_dir, 'oversmoothing_accuracy.png')
    plt.savefig(acc_plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Accuracy plot saved to {acc_plot_path}")
    
    # Plot Dirichlet Energy
    plt.figure(figsize=(8, 5))
    for model_name, style in styles.items():
        sub_df = df[df['Model'] == model_name]
        plt.plot(
            sub_df['Depth'], 
            sub_df['Dirichlet_Energy'], 
            marker=style['marker'], 
            linestyle=style['linestyle'],
            linewidth=style['linewidth'],
            alpha=style['alpha'],
            label=model_name
        )
    plt.xlabel('Model Depth (L)')
    plt.ylabel('Dirichlet Energy')
    plt.yscale('log') # Dirichlet energy decays exponentially, log-scale is best
    plt.title('Cora Node Representation Dirichlet Energy vs. Depth')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(handlelength=3.5)
    energy_plot_path = os.path.join(plots_dir, 'oversmoothing_energy.png')
    plt.savefig(energy_plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Dirichlet energy plot saved to {energy_plot_path}")

if __name__ == "__main__":
    run_experiment()
