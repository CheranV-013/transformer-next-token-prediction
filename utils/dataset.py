
import torch

block_size = 128
batch_size = 64

def split_data(data):
    split_index = int(0.9 * len(data))

    train_data = data[:split_index]
    val_data = data[split_index:]

    return train_data, val_data


def get_batch(data, device):

    ix = torch.randint(
        len(data) - block_size,
        (batch_size,)
    )

    x = torch.stack([
        data[i:i + block_size] for i in ix
    ])

    y = torch.stack([
        data[i + 1:i + block_size + 1] for i in ix
    ])

    x = x.to(device)
    y = y.to(device)

    return x, y
