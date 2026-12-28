# -*- coding: utf-8 -*-
"""
3D_CNN_model.py

Simple 3D neural network based on the Pytorch tutorial available at:
    PyTorch "Neural Networks" tutorial, but converted for 3D
    
"""
import numpy as np
import torch
import torchvision
import torch.nn as nn
from torchvision.transforms import v2


def conv_block(in_ch, out_ch):
    """ Returns nn.Sequential(Conv3d -> BatchNorm 3d -> ReLU -> MaxPool3d)"""
    return nn.Sequential(nn.Conv3d(in_ch, out_ch, padding = 1, kernel_size = 3),
                         nn.BatchNorm3d(out_ch),
                         nn.ReLU(),
                         nn.MaxPool3d(2)
                         )
    
class Simple3DCNN(nn.Module):
    def __init__(self, dropout=0.3):
        super().__init__()
        
        self.features = nn.Sequential(
                conv_block(1, 16),
                conv_block(16, 32),
                conv_block(32, 64),
            )

        #self.features
        #self.pool
        self.pool = nn.AdaptiveMaxPool3d(1) #changed from adaptiveavgpool
        
        #self.head
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(p=dropout), nn.Linear(64, 1))

        
    def forward(self, x):
        x = self.features(x)
        x = self.pool(x) 
        x = self.head(x)
        
        #fetaures
        return x
        
        
if __name__ == "__main__":
    model = Simple3DCNN()
    x = torch.randn(2,1,64,64,64)
    out = model(x)
    print("output:", out.shape)
    n_params = 0
    for p in model.parameters():
        n_params += p.numel()
    print("params:", n_params)
    
    #dummy imput
    