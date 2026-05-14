import torch.nn.functional as F 
import torch.nn as nn  

class PredictionHead(nn.Module): 
    """MLP head that maps spatial embeddings to a single unbounded score per stock."""
    def __init__(self, in_features=64, hidden_features=32, dropout=0.2):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features) 
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_features, 1) 

    def forward(self, x): 
        x = F.relu(self.fc1(x))
        x = self.dropout(x) 
        x = self.fc2(x) 
        return x 

        
