"""
RNN and LSTM from scratch (PyTorch) - Part B
No nn.RNN / nn.LSTM used. Cells are implemented manually.

RNN cell: h_t = tanh(x_t @ Wxh + h_{t-1} @ Whh + b_h)
LSTM cell: forget, input, candidate, output gates - standard formulation.

Author: Shah Khan Aslam (F25-016) - Individual work, AI + Internet help allowed, no classfellow.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class RNNFromScratch(nn.Module):
    def __init__(self, vocab_size, embed_dim=100, hidden_dim=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.hidden_dim = hidden_dim
        self.Wxh = nn.Parameter(torch.randn(embed_dim, hidden_dim) * 0.1)
        self.Whh = nn.Parameter(torch.randn(hidden_dim, hidden_dim) * 0.1)
        self.bh = nn.Parameter(torch.zeros(hidden_dim))
        self.fc = nn.Linear(hidden_dim, 2)

    def forward(self, x):
        # x: (batch, seq_len)
        emb = self.embedding(x)  # (batch, seq, embed)
        batch = x.size(0)
        h = torch.zeros(batch, self.hidden_dim, device=x.device)
        for t in range(emb.size(1)):
            xt = emb[:, t, :]
            h = torch.tanh(xt @ self.Wxh + h @ self.Whh + self.bh)
        return self.fc(h)


class LSTMFromScratch(nn.Module):
    def __init__(self, vocab_size, embed_dim=100, hidden_dim=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.hidden_dim = hidden_dim
        # Combined weights for 4 gates: f, i, g, o
        self.Wx = nn.Parameter(torch.randn(embed_dim, hidden_dim * 4) * 0.1)
        self.Wh = nn.Parameter(torch.randn(hidden_dim, hidden_dim * 4) * 0.1)
        self.b = nn.Parameter(torch.zeros(hidden_dim * 4))
        self.fc = nn.Linear(hidden_dim, 2)

    def forward(self, x):
        emb = self.embedding(x)
        batch = x.size(0)
        h = torch.zeros(batch, self.hidden_dim, device=x.device)
        c = torch.zeros(batch, self.hidden_dim, device=x.device)
        H = self.hidden_dim
        for t in range(emb.size(1)):
            xt = emb[:, t, :]
            gates = xt @ self.Wx + h @ self.Wh + self.b
            f = torch.sigmoid(gates[:, 0:H])
            i = torch.sigmoid(gates[:, H:2*H])
            g = torch.tanh(gates[:, 2*H:3*H])
            o = torch.sigmoid(gates[:, 3*H:4*H])
            c = f * c + i * g
            h = o * torch.tanh(c)
        return self.fc(h)
