import torch
from torch import Tensor
from jaxtyping import Float

def silu(x: Float[Tensor, " ..."]) -> Float[Tensor, " ..."]:
    return x * torch.sigmoid(x)

def softmax(x: Float[Tensor, "..."], dim: int) -> Float[Tensor, "..."]:
    v_max: Float[Tensor, "..."] = torch.amax(x, dim=dim, keepdim=True)
    v: Float[Tensor, "..."] = torch.exp(x - v_max) / torch.sum(torch.exp(x - v_max), dim=dim, keepdim=True)
    return v