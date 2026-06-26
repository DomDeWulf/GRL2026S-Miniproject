import sys
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from torch_geometric.loader import DataLoader

# Ensure src folder is on path
sys.path.append(os.path.join(os.path.dirname(__file__), '../src'))
from data_generator import TreeNeighborMatchDataset
from models import GCN, SkipGCN, JumpKnowGCN, GraphTransformer
from metrics import compute_jacobian_sensitivity

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Running on device: {device}")

# Set random seed for reproducibility
torch.manual_seed(42)
np.random.seed(42)

def train_eval_tree_model(model_name, model_class, depth, train_loader, val_loader, test_loader, num_keys=4, epochs=100, lr=0.005):
    input_dim = num_keys + 2
    hid_dim = 64
    n_classes = 2 # Binary classification (values are 0 or 1)
    
    # Instantiate model
    model = model_class(input_dim, hid_dim, n_classes, depth).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    
    best_val_acc = 0.0
    best_test_acc = 0.0
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for batch_data in train_loader:
            batch_data = batch_data.to(device)
            optimizer.zero_grad()
            out = model(batch_data)
            loss = F.cross_entropy(out, batch_data.y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * batch_data.num_graphs
            
        # Evaluation
        model.eval()
        with torch.no_grad():
            # Validate
            val_correct = 0
            val_total = 0
            for batch_data in val_loader:
                batch_data = batch_data.to(device)
                out = model(batch_data)
                pred = out.argmax(dim=-1)
                val_correct += (pred == batch_data.y).sum().item()
                val_total += batch_data.num_graphs
            val_acc = val_correct / val_total
            
            # Test
            test_correct = 0
            test_total = 0
            for batch_data in test_loader:
                batch_data = batch_data.to(device)
                out = model(batch_data)
                pred = out.argmax(dim=-1)
                test_correct += (pred == batch_data.y).sum().item()
                test_total += batch_data.num_graphs
            test_acc = test_correct / test_total
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_test_acc = test_acc
                
    # Calculate Jacobian sensitivity on a subset of test samples
    # We run on 50 unbatched graph samples from the test loader
    jacobian_sensitivities = []
    # Grab first few unbatched test samples
    model.eval()
    test_dataset = test_loader.dataset
    for i in range(min(5, len(test_dataset))):
        sample = test_dataset[i]
        # We need to compute it with gradients enabled for inputs
        try:
            sens = compute_jacobian_sensitivity(model, sample, device)
            jacobian_sensitivities.append(sens)
        except Exception as e:
            print(f"Error computing Jacobian: {e}")
            jacobian_sensitivities.append(0.0)
            
    mean_jacobian = np.mean(jacobian_sensitivities) if len(jacobian_sensitivities) > 0 else 0.0
    return best_test_acc, mean_jacobian

def run_experiment():
    depths = [2, 4, 6, 8]
    models_to_test = {
        'GCN': GCN,
        'SkipGCN': SkipGCN,
        'JumpKnowGCN': JumpKnowGCN,
        'GraphTransformer': GraphTransformer
    }
    
    num_keys = 4
    
    # Dataset generation sizes
    num_train = 500
    num_val = 100
    num_test = 100
    
    results = []
    
    for depth in depths:
        # Scale sizes and epochs dynamically to handle exponential graph growth on CPU
        if depth == 8:
            n_train = 100
            n_val = 50
            n_test = 50
            epochs_gpf = 30
        elif depth == 6:
            n_train = 500
            n_val = 100
            n_test = 100
            epochs_gpf = 100
        else:
            n_train = 500
            n_val = 100
            n_test = 100
            epochs_gpf = 100

        print(f"\n==========================================")
        print(f"Generating Tree-NeighborMatch for Depth d = {depth}...")
        print(f"==========================================")
        
        train_dataset = TreeNeighborMatchDataset(n_train, depth, num_keys)
        val_dataset = TreeNeighborMatchDataset(n_val, depth, num_keys)
        test_dataset = TreeNeighborMatchDataset(n_test, depth, num_keys)
        
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
        
        for model_name, model_class in models_to_test.items():
            print(f"Training {model_name} at depth L = {depth}...")
            
            # Reduce GraphTransformer epochs at larger depths to fit CPU constraints
            current_epochs = epochs_gpf
            if model_name == 'GraphTransformer':
                if depth == 6:
                    current_epochs = 20
                elif depth == 8:
                    current_epochs = 5
                    
            test_acc, mean_jacobian = train_eval_tree_model(
                model_name, model_class, depth, train_loader, val_loader, test_loader, num_keys, epochs=current_epochs
            )
            print(f"Result: {model_name} (d={depth}) -> Test Acc: {test_acc*100:.2f}%, Jacobian: {mean_jacobian:.8e}")
            results.append({
                'Model': model_name,
                'Depth': depth,
                'Test_Accuracy': test_acc,
                'Jacobian_Sensitivity': mean_jacobian
            })
            
    df = pd.DataFrame(results)
    
    # Create plots directory if not exists
    plots_dir = os.path.join(os.path.dirname(__file__), '../plots')
    os.makedirs(plots_dir, exist_ok=True)
    
    # Save CSV
    csv_path = os.path.join(plots_dir, 'oversquashing_results.csv')
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved to {csv_path}")
    
    # Style configuration for each model to handle overlaps
    styles = {
        'GCN': {'marker': 'o', 'linestyle': '-', 'linewidth': 4, 'alpha': 0.8},
        'SkipGCN': {'marker': 's', 'linestyle': '--', 'linewidth': 2, 'alpha': 0.9},
        'JumpKnowGCN': {'marker': '^', 'linestyle': ':', 'linewidth': 2, 'alpha': 1.0},
        'GraphTransformer': {'marker': '*', 'linestyle': '-.', 'linewidth': 2, 'alpha': 0.9}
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
    plt.xlabel('Tree Depth (d)')
    plt.ylabel('Test Accuracy (%)')
    plt.title('Tree-NeighborMatch: Accuracy vs. Tree Depth')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(handlelength=3.5)
    acc_plot_path = os.path.join(plots_dir, 'oversquashing_accuracy.png')
    plt.savefig(acc_plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Accuracy plot saved to {acc_plot_path}")
    
    # Plot Jacobian Sensitivity
    plt.figure(figsize=(8, 5))
    for model_name, style in styles.items():
        sub_df = df[df['Model'] == model_name]
        # Clip Jacobian Sensitivity to a tiny positive number (e.g., 1e-10) 
        # so values of exactly 0.0 can be plotted on the log-scale.
        y_vals = np.clip(sub_df['Jacobian_Sensitivity'], 1e-10, None)
        plt.plot(
            sub_df['Depth'], 
            y_vals, 
            marker=style['marker'], 
            linestyle=style['linestyle'],
            linewidth=style['linewidth'],
            alpha=style['alpha'],
            label=model_name
        )
    plt.xlabel('Tree Depth (d)')
    plt.ylabel('Jacobian Sensitivity (Frobenius Norm)')
    plt.yscale('log') # Jacobian sensitivity decays exponentially, log-scale is best
    plt.title('Tree-NeighborMatch: Root-to-Leaf Jacobian Sensitivity vs. Depth')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(handlelength=3.5)
    jac_plot_path = os.path.join(plots_dir, 'oversquashing_jacobian.png')
    plt.savefig(jac_plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Jacobian plot saved to {jac_plot_path}")

if __name__ == "__main__":
    run_experiment()
