import os
import sys
import torch
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np

# Find the project directory dynamically based on this script's location
src_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.dirname(src_dir)
sys.path.append(src_dir)

try:
    from data_generator import generate_tree_sample
except ImportError as e:
    print("Could not import generate_tree_sample:", e)
    sys.exit(1)

from torch_geometric.datasets import Planetoid

def visualize_tree():
    print("Generating Tree-NeighborMatch graph visualization...")
    # Generate tree sample with depth=3 (15 nodes)
    depth = 3
    num_keys = 4
    data = generate_tree_sample(depth=depth, num_keys=num_keys)
    
    # Reconstruct networkx graph
    edge_index = data.edge_index.cpu().numpy()
    G = nx.DiGraph()
    num_nodes = data.x.shape[0]
    G.add_nodes_from(range(num_nodes))
    for u, v in zip(edge_index[0], edge_index[1]):
        G.add_edge(u, v)
        
    # Calculate layout: child to parent, tree structure
    pos = {}
    leaf_start = 2 ** depth - 1
    
    # 1. Position leaves at bottom
    num_leaves = 2 ** depth
    for idx, leaf_idx in enumerate(range(leaf_start, num_nodes)):
        pos[leaf_idx] = (idx - (num_leaves - 1) / 2.0, 0.0)
        
    # 2. Position parents bottom-up
    for d in range(depth - 1, -1, -1):
        level_start = 2 ** d - 1
        level_end = 2 ** (d + 1) - 1
        for parent_idx in range(level_start, level_end):
            c1 = 2 * parent_idx + 1
            c2 = 2 * parent_idx + 2
            pos[parent_idx] = ((pos[c1][0] + pos[c2][0]) / 2.0, depth - d)
            
    keys = data.x[:, :num_keys].argmax(dim=-1).cpu().numpy()
    values = data.x[:, num_keys:].argmax(dim=-1).cpu().numpy()
    
    target_leaf = data.target_leaf_idx
    target_key = keys[0]
    
    node_colors = []
    for i in range(num_nodes):
        if i == 0:
            node_colors.append('#E74C3C') # Root (Query Key) - Red
        elif i == target_leaf:
            node_colors.append('#F1C40F') # Target Leaf - Gold
        elif i >= leaf_start:
            node_colors.append('#3498DB') # Other Leaves - Blue
        else:
            node_colors.append('#BDC3C7') # Intermediate Nodes - Grey
            
    plt.figure(figsize=(10, 6))
    
    # Draw edges
    nx.draw_networkx_edges(
        G, pos,
        arrows=True,
        arrowstyle='-|>',
        arrowsize=15,
        edge_color='#7F8C8D',
        width=1.5
    )
    
    # Draw nodes
    nx.draw_networkx_nodes(
        G, pos,
        node_color=node_colors,
        node_size=800,
        edgecolors='#2C3E50',
        linewidths=1.2
    )
    
    # Draw node labels (indices) inside the nodes
    nx.draw_networkx_labels(
        G, pos,
        labels={i: str(i) for i in range(num_nodes)},
        font_size=10,
        font_weight='bold',
        font_color='#2C3E50'
    )
    
    # Highlight path from target leaf to root
    curr = target_leaf
    highlight_edges = []
    while curr > 0:
        parent = (curr - 1) // 2
        highlight_edges.append((curr, parent))
        curr = parent
        
    nx.draw_networkx_edges(
        G, pos,
        edgelist=highlight_edges,
        arrows=True,
        arrowstyle='-|>',
        arrowsize=18,
        edge_color='#E67E22', # Orange highlight path
        width=2.5
    )
    
    # Custom legend for node types
    legend_handles = [
        plt.scatter([], [], c='#E74C3C', label=f'Root Node (Query Key: {target_key}, Target y: {data.y.item()})', edgecolors='#2C3E50', s=100),
        plt.scatter([], [], c='#F1C40F', label=f'Target Leaf (Key: {keys[target_leaf]}, Val: {values[target_leaf]})', edgecolors='#2C3E50', s=100),
        plt.scatter([], [], c='#3498DB', label='Other Leaf Nodes', edgecolors='#2C3E50', s=100),
        plt.scatter([], [], c='#BDC3C7', label='Intermediate Nodes', edgecolors='#2C3E50', s=100),
    ]
    plt.legend(handles=legend_handles, loc='upper right', frameon=True, facecolor='white', edgecolor='#BDC3C7')
    
    plt.xlim(-4.2, 4.2)
    plt.ylim(-0.5, 3.5)
    plt.axis('off')
    plt.tight_layout()
    
    # Save the output image
    proj_plots_dir = os.path.join(project_dir, "plots")
    os.makedirs(proj_plots_dir, exist_ok=True)
    tree_img_path = os.path.join(proj_plots_dir, "tree_neighbormatch_visualization.png")
    plt.savefig(tree_img_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Tree-NeighborMatch visualization saved to {tree_img_path}")

def visualize_cora():
    print("Loading Cora dataset...")
    cora_path = os.path.join(project_dir, 'Cora')
    dataset = Planetoid(root=cora_path, name='Cora')
    data = dataset[0]
    
    class_names = [
        "Theory",
        "Genetic Algorithms",
        "Neural Networks",
        "Probabilistic Methods",
        "Reinforcement Learning",
        "Rule Learning",
        "Case-Based"
    ]
    
    edge_index = data.edge_index.cpu().numpy()
    G = nx.Graph()
    G.add_nodes_from(range(data.num_nodes))
    for u, v in zip(edge_index[0], edge_index[1]):
        G.add_edge(u, v)
        
    print("Extracting local subgraph of Cora...")
    degrees = dict(G.degree())
    sorted_nodes = sorted(degrees.items(), key=lambda x: x[1], reverse=True)
    hub_node = sorted_nodes[0][0]
    
    ego_nodes = nx.single_source_shortest_path_length(G, hub_node, cutoff=2)
    subgraph_nodes = list(ego_nodes.keys())
    
    if len(subgraph_nodes) > 80:
        subgraph_nodes = sorted(subgraph_nodes, key=lambda x: degrees[x], reverse=True)[:80]
        if hub_node not in subgraph_nodes:
            subgraph_nodes.append(hub_node)
            
    subgraph = G.subgraph(subgraph_nodes)
    pos = nx.spring_layout(subgraph, seed=42, k=0.3)
    
    # Use the node ordering returned by subgraph.nodes() to ensure colors and sizes align correctly
    draw_nodes = list(subgraph.nodes())
    labels = data.y[draw_nodes].cpu().numpy()
    
    colors = [
        '#1ABC9C', # Turquoise
        '#2ECC71', # Emerald
        '#3498DB', # Blue
        '#9B59B6', # Purple
        '#F1C40F', # Yellow
        '#E67E22', # Orange
        '#E74C3C'  # Red
    ]
    
    node_colors = [colors[label % len(colors)] for label in labels]
    
    plt.figure(figsize=(10, 8))
    
    # Draw edges
    nx.draw_networkx_edges(
        subgraph, pos,
        edge_color='#BDC3C7',
        alpha=0.5,
        width=1.0
    )
    
    # Draw nodes
    sizes = [300 if n == hub_node else 100 for n in draw_nodes]
    edge_colors = ['#2C3E50' if n == hub_node else '#7F8C8D' for n in draw_nodes]
    linewidths = [2.0 if n == hub_node else 0.8 for n in draw_nodes]
    
    nx.draw_networkx_nodes(
        subgraph, pos,
        node_color=node_colors,
        node_size=sizes,
        edgecolors=edge_colors,
        linewidths=linewidths
    )
    
    legend_handles = []
    for lbl in range(len(class_names)):
        handle = plt.scatter([], [], c=colors[lbl % len(colors)], label=class_names[lbl], edgecolors='#2C3E50', s=80)
        legend_handles.append(handle)
        
    plt.legend(handles=legend_handles, title="Paper Categories", loc="upper right", frameon=True, facecolor="white", edgecolor="#BDC3C7")
    
    hub_pos = pos[hub_node]
    plt.annotate(f"Hub Paper (ID {hub_node})", xy=hub_pos, xytext=(hub_pos[0]+0.12, hub_pos[1]+0.12),
                 arrowprops=dict(facecolor='#2C3E50', shrink=0.08, width=1.0, headwidth=6),
                 fontsize=9, fontweight='bold', bbox=dict(boxstyle="round,pad=0.3", facecolor="#EAEDED", edgecolor="#7F8C8D", alpha=0.9))
                 
    plt.axis('off')
    plt.tight_layout()
    
    # Save the output image
    proj_plots_dir = os.path.join(project_dir, "plots")
    cora_img_path = os.path.join(proj_plots_dir, "cora_subgraph_visualization.png")
    plt.savefig(cora_img_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Cora visualization saved to {cora_img_path}")

if __name__ == "__main__":
    visualize_tree()
    visualize_cora()
    print("Done! Both visualizations completed successfully.")
