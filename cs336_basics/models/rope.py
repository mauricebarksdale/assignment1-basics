import torch
from torch import nn

class RotaryPositionalEmbedding(nn.Module):
    def __init__(
        self,
        theta: float,
        d_k: int,
        max_seq_len: int,
        device: torch.device | None = None
    ) -> None:
        super().__init__()
        self.theta: float = theta
        self.d_k: int = d_k
        self.max_seq_len: int = max_seq_len

        inv_freq: torch.Tensor = 1.0 / (self.theta ** (torch.arange(0, d_k, 2, device=device).float() / d_k))
        positions: torch.Tensor = torch.arange(self.max_seq_len, device=device, dtype=inv_freq.dtype)
        angles: torch.Tensor = torch.outer(positions, inv_freq)
        self.register_buffer("cos_table", torch.cos(angles), persistent=True)
        self.register_buffer("sin_table", torch.sin(angles), persistent=True)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        cos: torch.Tensor = self.cos_table[token_positions]
        sin: torch.Tensor = self.sin_table[token_positions]

        x_even: torch.Tensor = x[..., 0::2]
        x_odd: torch.Tensor = x[..., 1::2]

        rotated_even: torch.Tensor = x_even * cos - x_odd * sin
        rotated_odd: torch.Tensor = x_even * sin + x_odd * cos

        return torch.stack((rotated_even, rotated_odd), dim=-1).flatten(-2)