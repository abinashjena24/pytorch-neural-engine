import torch
from torch.utils.data import Dataset, DataLoader


class SequenceDataset(Dataset):
    def __init__(self):
        self.sequences = [
            [1, 2, 3],
            [4, 5],
            [6, 7, 8, 9],
            [10, 11, 12]
        ]

        self.labels = [0, 1, 0, 1]

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        sequence = torch.tensor(
            self.sequences[idx],
            dtype=torch.long
        )

        label = torch.tensor(
            self.labels[idx],
            dtype=torch.long
        )

        return sequence, label
    
def custom_collate(batch):
    sequences, labels = zip(*batch)

    lengths = torch.tensor(
        [len(seq) for seq in sequences],
        dtype=torch.long
    )

    max_length = max(lengths).item()

    padded_sequences = torch.zeros(
        len(sequences),
        max_length,
        dtype=torch.long
    )

    for i, seq in enumerate(sequences):
        padded_sequences[i, :len(seq)] = seq

    labels = torch.stack(labels)

    return padded_sequences, labels, lengths

dataset = SequenceDataset()

loader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=False,
    collate_fn=custom_collate
)

for sequences, labels, lengths in loader:
    print("Padded sequences:")
    print(sequences)

    print("Labels:")
    print(labels)

    print("Original lengths:")
    print(lengths)

    print("Batch shape:", sequences.shape)