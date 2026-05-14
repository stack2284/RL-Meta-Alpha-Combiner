from typing import Any

import torch 
import torch.nn as nn 
import torch.nn.functional as F 
from torch_geometric.nn import RGATConv 

class MultiRelationalSpatialEncoder(nn.Module) : 
    def __init__(self, 
                in_channel=64, 
                hidden_channel=64, 
                num_relations=3, 
                heads_layer1=4, 
                dropout=0.3
                ): 
        super().__init__() 
        self.dropout = dropout
        
        # layer 1 multi head attention across diffrent relations types 
        self.conv1 = RGATConv(
            in_channels=in_channel, 
            out_channels=hidden_channel, 
            num_relations=num_relations,
            heads=heads_layer1, 
            concat=True
            )
        # Layer 2: Single-head aggregation to compress back to hidden_channels
        self.conv2 = RGATConv(
            in_channels=hidden_channel*heads_layer1, 
            out_channels=hidden_channel, 
            num_relations=num_relations,
            heads=1, 
            concat=False
            )
        
        self.skip_layer = nn.Linear(in_channel , hidden_channel )
        
    def forward (self , x , edge_layer , edge_type) : 
        residual = self.skip_layer(x) 

        x = self.conv1(x , edge_layer , edge_type)
        x = F.elu(x) 
        x = F.dropout(x , p= self.dropout , training=self.training)


        x = self.conv2(x , edge_layer , edge_type) 
        x = x + residual 
        return x 