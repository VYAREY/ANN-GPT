import torch
from torch.utils.data import Dataset

class TextDataset(Dataset):
    def __init__(self, ids, block_size):
        self.ids = ids
        self.block_size = block_size
    
    def __len__(self):
        return (len(self.ids) - 1) // self.block_size

    def __getitem__(self, idx):
        start = idx * self.block_size
        x = torch.tensor(self.ids[start:start+self.block_size])
        y = torch.tensor(self.ids[start+1:start+1+self.block_size])
        return x, y