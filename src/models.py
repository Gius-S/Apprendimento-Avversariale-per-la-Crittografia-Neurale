import torch
import torch.nn as nn
from config import MSG_LEN, KEY_LEN, HIDDEN_SIZE


class CryptoNet(nn.Module):
    """
    MLP a tre layer lineari con attivazione Tanh.

    Architettura:
        input  →  Linear(in,     hidden)  →  Tanh
               →  Linear(hidden, hidden)  →  Tanh
               →  Linear(hidden, out)     →  Tanh
    """

    def __init__(self, in_size: int, out_size: int, hidden_size: int = HIDDEN_SIZE):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_size,     hidden_size),
              nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
              nn.Tanh(),
            nn.Linear(hidden_size, out_size),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CryptoNetConv(nn.Module):
    """
    Rete ibrida FC + CNN 1D con attivazioni Sigmoid e Tanh finale.

      Architettura:
          input  →  Linear(in_size, out_size * 2)  →  Sigmoid
                 →  Unsqueeze(1)
                 →  Conv1d(1,  2, k=4, s=1, p=2)   →  Sigmoid
                 →  Conv1d(2,  4, k=2, s=2, p=0)   →  Sigmoid
                 →  Conv1d(4,  4, k=1, s=1, p=0)   →  Sigmoid
                 →  Conv1d(4,  1, k=1, s=1, p=0)   →  Tanh
                 →  Squeeze(1)

    """
    def __init__(self, in_size: int, out_size: int):
        super().__init__()

        hidden_mixed = out_size * 2
        self.fc_in = nn.Linear(in_size, hidden_mixed)

        # Strides: 1, 2, 1, 1
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=2, kernel_size=4, stride=1, padding=2),
            nn.Sigmoid(),

            nn.Conv1d(in_channels=2, out_channels=4, kernel_size=2, stride=2, padding=0),
            nn.Sigmoid(),

            nn.Conv1d(in_channels=4, out_channels=4, kernel_size=1, stride=1, padding=0),
            nn.Sigmoid(),

            nn.Conv1d(in_channels=4, out_channels=1, kernel_size=1, stride=1, padding=0),
            nn.Tanh()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.sigmoid(self.fc_in(x))  
        x = x.unsqueeze(1)                
        x = self.conv(x)                  
        x = x.squeeze(1)                  
        return x


def build_agents(arch: str = "mlp"):
    """
    Costruisce Alice, Bob ed Eve con l'architettura specificata.

    Args:
        arch: "mlp"  → CryptoNet   (Linear + Tanh, v2 del progetto)
              "conv" → CryptoNetConv (FC + Conv1d, paper originale)

    Returns:
        (alice, bob, eve)
    """
    if arch == "conv":
        cls = CryptoNetConv
    else:
        cls = CryptoNet

    alice = cls(in_size=MSG_LEN + KEY_LEN, out_size=MSG_LEN)
    bob   = cls(in_size=MSG_LEN + KEY_LEN, out_size=MSG_LEN)
    eve   = cls(in_size=MSG_LEN,           out_size=MSG_LEN)
    return alice, bob, eve
