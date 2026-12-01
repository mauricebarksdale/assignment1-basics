import torch
from torch import nn, Tensor
from jaxtyping import Float, Int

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

        inv_freq: Float[Tensor, " half_d_k"] = 1.0 / (self.theta ** (torch.arange(0, d_k, 2, device=device).float() / d_k))
        positions: Float[Tensor, " max_seq_len"] = torch.arange(self.max_seq_len, device=device, dtype=inv_freq.dtype)
        angles: Float[Tensor, "max_seq_len half_d_k"] = torch.outer(positions, inv_freq)
        self.register_buffer("cos_table", torch.cos(angles), persistent=True)
        self.register_buffer("sin_table", torch.sin(angles), persistent=True)

    def forward(
        self, x: Float[Tensor, "... seq d_k"], token_positions: Int[Tensor, "... seq"]
    ) -> Float[Tensor, "... seq d_k"]:
        cos: Float[Tensor, "... seq half_d_k"] = self.cos_table[token_positions]
        sin: Float[Tensor, "... seq half_d_k"] = self.sin_table[token_positions]

        x_even: Float[Tensor, "... seq half_d_k"] = x[..., 0::2]
        x_odd: Float[Tensor, "... seq half_d_k"] = x[..., 1::2]

        rotated_even: Float[Tensor, "... seq half_d_k"] = x_even * cos - x_odd * sin
        rotated_odd: Float[Tensor, "... seq half_d_k"] = x_even * sin + x_odd * cos

        return torch.stack((rotated_even, rotated_odd), dim=-1).flatten(-2)