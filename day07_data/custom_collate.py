import torch
from torch.nn.utils.rnn import pad_sequence

def custom_collate(batch):
    sequences = batch
    lengths = torch.tensor([len(seq) for seq in sequences])
    
    padded = pad_sequence(sequences,batch_first=True,padding_value=0)
    
    return padded,lengths

