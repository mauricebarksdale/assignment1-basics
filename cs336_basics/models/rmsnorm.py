import torch
from torch import nn, Tensor
from einops import einsum
from jaxtyping import Float

class RMSNorm(nn.Module):
    def __init__(
        self,
        d_model: int,
        eps: float = 1e-5,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.d_model: int = d_model
        self.eps: float = eps
        self.g: Float[Tensor, " d_model"] = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))

    def forward(self, x: Float[Tensor, "batch_size seq d_model"]) -> Float[Tensor, "batch_size seq d_model"]:
        in_dtype: torch.dtype = x.dtype
        x = x.to(torch.float32)
        rms_x: Float[Tensor, "batch_size seq 1"] = ((x ** 2).mean(dim=-1, keepdim=True) + self.eps) ** 0.5
        result = einsum(x / rms_x, self.g, "batch_size seq d_model, d_model -> batch_size seq d_model")
        return result.to(in_dtype)