import torch
import torch.nn as nn


# ---------------- PATCH EMBEDDING ----------------
class PatchEmbedding(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_channels=3, embed_dim=256):
        super().__init__()
        self.num_patches = (img_size // patch_size) ** 2

        self.proj = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )

    def forward(self, x):
        x = self.proj(x)           # [B, 256, 14, 14]
        x = x.flatten(2)           # [B, 256, 196]
        x = x.transpose(1, 2)      # [B, 196, 256]
        return x


# ---------------- POSITIONAL ENCODING ----------------
class PositionalEncoding(nn.Module):
    def __init__(self, num_patches, embed_dim):
        super().__init__()
        self.pos_embed = nn.Parameter(
            torch.zeros(1, num_patches, embed_dim)
        )
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x):
        return x + self.pos_embed


# ---------------- TRANSFORMER BLOCK ----------------
class TransformerBlock(nn.Module):
    def __init__(self, embed_dim=256, num_heads=8, mlp_dim=512, dropout=0.3):
        super().__init__()

        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim, num_heads, batch_first=True
        )

        self.norm2 = nn.LayerNorm(embed_dim)

        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, embed_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        # Self-attention
        attn_out, _ = self.attn(x, x, x)
        x = self.norm1(x + attn_out)

        # Feed-forward
        mlp_out = self.mlp(x)
        x = self.norm2(x + mlp_out)

        return x


# ---------------- VISION TRANSFORMER ----------------
class VisionTransformer(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()

        self.patch_embed = PatchEmbedding()
        self.pos_embed = PositionalEncoding(
            self.patch_embed.num_patches, 256
        )

        # Increased depth from 4 → 6
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock() for _ in range(6)
        ])

        self.norm = nn.LayerNorm(256)

        # Dropout before classifier
        self.dropout = nn.Dropout(0.3)

        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.patch_embed(x)
        x = self.pos_embed(x)

        for block in self.transformer_blocks:
            x = block(x)

        x = self.norm(x)
        x = x.mean(dim=1)          # Global Average Pooling
        x = self.dropout(x)
        x = self.classifier(x)

        return x