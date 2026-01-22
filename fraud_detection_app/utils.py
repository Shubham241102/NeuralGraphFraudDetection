import torch
import torch.nn as nn
import torch.nn.functional as F
import networkx as nx
import pandas as pd
import numpy as np

# 1. Define the GCN Layer Logic
class GCNLayer(nn.Module):
    def __init__(self, in_feats, out_feats):
        super(GCNLayer, self).__init__()
        self.linear = nn.Linear(in_feats, out_feats)

    def forward(self, g, feature):
        # Creating the adjacency matrix with self-loops
        adj = nx.to_numpy_array(g) + np.eye(g.number_of_nodes())
        degree = np.array(adj.sum(1))
        # Normalization: D^-0.5 * A * D^-0.5
        d_inv_sqrt = np.power(degree, -0.5).flatten()
        d_mat_inv_sqrt = np.diag(d_inv_sqrt)
        norm_adj = d_mat_inv_sqrt @ adj @ d_mat_inv_sqrt
        
        # Matrix multiplication for graph convolution
        h = self.linear(feature)
        return torch.FloatTensor(norm_adj) @ h

# 2. The Full Model
class FraudGNN(nn.Module):
    def __init__(self, in_feats, h_feats, num_classes):
        super(FraudGNN, self).__init__()
        self.conv1 = GCNLayer(in_feats, h_feats)
        self.conv2 = GCNLayer(h_feats, num_classes)

    def forward(self, g, in_feat):
        h = self.conv1(g, in_feat)
        h = F.relu(h)
        h = self.conv2(g, h)
        return h

def run_fraud_inference(df):
    # Map users to numerical IDs
    nodes = pd.unique(df[['sender', 'receiver']].values.ravel())
    mapping = {node: i for i, node in enumerate(nodes)}
    
    G = nx.Graph()
    G.add_nodes_from(range(len(nodes)))
    for _, row in df.iterrows():
        G.add_edge(mapping[row['sender']], mapping[row['receiver']], weight=row['amount'])
    
    # Feature Engineering: Use Degree and Transaction Amount as features
    features = torch.randn(len(nodes), 5) # Placeholder for real feature engineering
    
    model = FraudGNN(5, 16, 2)
    model.eval()
    
    with torch.no_grad():
        logits = model(G, features)
        probs = F.softmax(logits, dim=1)
        # Probability of being in 'Class 1' (Fraud)
        risk_scores = probs[:, 1].numpy()
        
    return G, nodes, risk_scores