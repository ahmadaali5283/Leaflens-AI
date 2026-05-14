import torch
import torch.nn as nn
import torch.nn.functional as F

# Architecture based on: "Vision Mamba" (Zhu et al., 2024) - arXiv: 2401.09417
class BidirectionalSSMBlock(nn.Module):
    def __init__(self, d_model: int, d_expand: int = None):
        super().__init__()
        if d_expand is None:
            d_expand = d_model * 2

        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, d_expand * 2)
        self.conv1d = nn.Conv1d(
            in_channels=d_expand,
            out_channels=d_expand,
            kernel_size=3,
            padding=1,
            groups=d_expand
        )
        # SSM approximation using Bidirectional GRU for CPU training
        self.ssm = nn.GRU(
            input_size=d_expand,
            hidden_size=d_expand,
            batch_first=True,
            bidirectional=True
        )
        self.out_proj = nn.Linear(d_expand * 2, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x_norm = self.norm(x)

        xz = self.in_proj(x_norm)
        x_branch, z_gate = xz.chunk(2, dim=-1)

        x_conv = self.conv1d(x_branch.permute(0, 2, 1))
        x_conv = F.silu(x_conv).permute(0, 2, 1)

        y_bidirectional, _ = self.ssm(x_conv)

        z_gated = F.silu(z_gate)
        z_gated = z_gated.repeat(1, 1, 2)
        y_gated = y_bidirectional * z_gated

        out = self.out_proj(y_gated)
        return out + residual


class MicroVim(nn.Module):
    def __init__(
        self,
        image_size: int = 64,
        patch_size: int = 8,
        num_classes: int = 15,
        dim: int = 64,
        depth: int = 4
    ):
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.dim = dim

        num_patches = (image_size // patch_size) ** 2
        self.num_patches = num_patches

        self.patch_embed = nn.Conv2d(
            in_channels=3,
            out_channels=dim,
            kernel_size=patch_size,
            stride=patch_size
        )

        # MIDDLE class token strategy for optimal bidirectional context (Table 5)
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches + 1, dim))

        self.vim_blocks = nn.ModuleList([
            BidirectionalSSMBlock(d_model=dim)
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]

        patches = self.patch_embed(x).flatten(2).transpose(1, 2)

        mid = self.num_patches // 2
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x_seq = torch.cat([
            patches[:, :mid, :],
            cls_tokens,
            patches[:, mid:, :]
        ], dim=1)

        x_seq = x_seq + self.pos_embed

        for block in self.vim_blocks:
            x_seq = block(x_seq)

        cls_out = x_seq[:, mid, :]
        cls_out = self.norm(cls_out)

        logits = self.head(cls_out)
        return logits
