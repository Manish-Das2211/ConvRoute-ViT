import math
import torch
import torch.nn.functional as F
from torch import nn, einsum

from einops import rearrange, repeat
from einops.layers.torch import Rearrange

from utils.drop_path import DropPath


# ---------------------------
# Helpers
# ---------------------------
def pair(t):
    return t if isinstance(t, tuple) else (t, t)

def init_weights(m):
    if isinstance(m, (nn.Linear, nn.Conv2d)):
        nn.init.xavier_normal_(m.weight)
        if getattr(m, "bias", None) is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.LayerNorm):
        nn.init.constant_(m.bias, 0)
        nn.init.constant_(m.weight, 1.0)


# ---------------------------
# Basic blocks
# ---------------------------
class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    """
    Standard MHSA but stores last attention map for routing.
    last_attn: [B, H, N, N]
    """
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim_head ** -0.5

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        init_weights(self.to_qkv)

        self.attend = nn.Softmax(dim=-1)
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        )

        self.last_attn = None

    def forward(self, x):
        b, n, _ = x.shape
        h = self.heads

        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=h), qkv)

        dots = einsum('b h i d, b h j d -> b h i j', q, k) * self.scale
        attn = self.attend(dots)
        self.last_attn = attn

        out = einsum('b h i j, b h j d -> b h i d', attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)


# ---------------------------
# Router/Compressor: routes twice safely (token count can change)
# ---------------------------
class ConvRouteCompressor(nn.Module):
    """
    "Pruning" here = selecting top-K tokens by CLS-attn, and compressing the rest into summary tokens.

    Output tokens = [CLS] + important_tokens (K) + summary_tokens (ph*pw)

    NOTE:
      - Important tokens kept: K = int(Pcur * keep_rate)
      - Summary tokens count: ph*pw = pool_hw[0] * pool_hw[1]
    """
    def __init__(
        self,
        dim: int,
        keep_rate: float = 0.6,     #  TUNE KEEP RATE HERE (per routing layer)
        pool_hw=(2, 2),             #  TUNE SUMMARY TOKENS: (2,2)=4, (2,4)=8, (4,4)=16
        warmup_epochs: int = 10,    #  TUNE: routing starts after warmup
        score_blend_alpha: float = 0.0
    ):
        super().__init__()
        self.dim = dim
        self.keep_rate = float(keep_rate)
        self.pool_hw = pool_hw
        self.warmup_epochs = int(warmup_epochs)
        self.score_blend_alpha = float(score_blend_alpha)

        # existing convs
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim, bias=False)
        self.pwconv = nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=False)

        # NEW: extra depthwise conv (efficient, may improve summary quality)
        self.dwconv2 = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim, bias=False)

        init_weights(self.dwconv)
        init_weights(self.pwconv)
        init_weights(self.dwconv2)

        num_summary = pool_hw[0] * pool_hw[1]
        self.summary_pos = nn.Parameter(torch.randn(1, num_summary, dim))

    @torch.no_grad()
    def _topk_indices(self, scores, k):
        return torch.topk(scores, k=k, dim=1, largest=True, sorted=False).indices

    @staticmethod
    def _choose_hw(p: int):
        """Choose near-square H,W with H*W >= p (pads tokens)."""
        if p <= 0:
            return 1, 1
        h = int(math.floor(math.sqrt(p)))
        w = int(math.ceil(p / max(h, 1)))
        if h * w < p:
            w += 1
        return h, w

    def forward(self, x, cls_scores, epoch: int):
        """
        x: [B, 1+Pcur, D]
        cls_scores: [B, Pcur]
        """
        B, N, D = x.shape
        cls = x[:, :1, :]
        tokens = x[:, 1:, :]
        Pcur = tokens.shape[1]

        # --- warmup: NO pruning ---
        if epoch < self.warmup_epochs or self.keep_rate >= 1.0 or Pcur <= 1:
            return x

        # --- build scores (optional blend) ---
        scores = cls_scores
        if self.score_blend_alpha > 0.0:
            tok_norm = tokens.norm(dim=-1)
            a = self.score_blend_alpha
            scores = (1 - a) * scores + a * tok_norm

        # Keep K important tokens
        K = max(1, int(Pcur * self.keep_rate))
        keep_idx = self._topk_indices(scores, K)  # [B,K]

        keep_idx_exp = keep_idx.unsqueeze(-1).expand(-1, -1, D)
        imp_tokens = tokens.gather(dim=1, index=keep_idx_exp)  # [B,K,D]

        # build mask for "unimportant"
        mask = torch.zeros(B, Pcur, device=x.device, dtype=torch.bool)
        mask.scatter_(1, keep_idx, True)

        unimp = tokens.clone()
        unimp[mask] = 0.0

        # scatter to 2D + conv
        H, W = self._choose_hw(Pcur)
        HW = H * W
        if HW != Pcur:
            pad = torch.zeros(B, HW - Pcur, D, device=x.device, dtype=unimp.dtype)
            unimp2 = torch.cat([unimp, pad], dim=1)  # [B,HW,D]
        else:
            unimp2 = unimp

        unimp_map = unimp2.view(B, H, W, D).permute(0, 3, 1, 2).contiguous()  # [B,D,H,W]

        #  conv chain on unimportant tokens: dwconv -> pwconv -> dwconv2
        unimp_map = self.dwconv(unimp_map)
        unimp_map = self.pwconv(unimp_map)
        unimp_map = self.dwconv2(unimp_map)

        # pool -> summary tokens
        ph, pw = self.pool_hw
        pooled = F.adaptive_avg_pool2d(unimp_map, output_size=(ph, pw))  # [B,D,ph,pw]
        summary = pooled.flatten(2).transpose(1, 2).contiguous()         # [B,ph*pw,D]
        summary = summary + self.summary_pos

        # output = CLS + important + summary
        out = torch.cat([cls, imp_tokens, summary], dim=1)
        return out


# ---------------------------
# Transformer block
# ---------------------------
class RoutedBlock(nn.Module):
    def __init__(self, dim, heads, dim_head, mlp_dim, dropout, stochastic_depth=0.0):
        super().__init__()
        self.attn = PreNorm(dim, Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout))
        self.ff = PreNorm(dim, FeedForward(dim, mlp_dim, dropout=dropout))
        self.drop_path = DropPath(stochastic_depth) if stochastic_depth > 0 else nn.Identity()

    def forward(self, x):
        x = x + self.drop_path(self.attn(x))
        x = x + self.drop_path(self.ff(x))
        return x

    def get_last_attn(self):
        return self.attn.fn.last_attn


# ---------------------------
# ViT with routing twice
# ---------------------------
class ViT(nn.Module):
    """
    Routing happens at route_layers (0-indexed block indices).
    You can route twice by setting route_layers with two indices.
    """
    def __init__(
        self,
        *,
        img_size,
        patch_size,
        num_classes,
        dim,
        depth,
        heads,
        mlp_dim_ratio,
        channels=3,
        dim_head=16,
        dropout=0.,
        emb_dropout=0.,
        stochastic_depth=0.1,

        route_layers=(3, 6),
        keep_rates=(0.5, 0.4),
        pool_hw=(2, 2),
        warmup_epochs=10,
        score_blend_alpha=0.0,

    ):
        super().__init__()

        image_height, image_width = pair(img_size)
        patch_height, patch_width = pair(patch_size)
        assert image_height % patch_height == 0 and image_width % patch_width == 0

        num_patches = (image_height // patch_height) * (image_width // patch_width)
        patch_dim = channels * patch_height * patch_width

        self.to_patch_embedding = nn.Sequential(
            Rearrange('b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1=patch_height, p2=patch_width),
            nn.Linear(patch_dim, dim)
        )

        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.pos_embedding = nn.Parameter(torch.randn(1, 1 + num_patches, dim))
        self.dropout = nn.Dropout(emb_dropout)

        sd_rates = torch.linspace(0, stochastic_depth, steps=depth).tolist()
        self.blocks = nn.ModuleList([
            RoutedBlock(
                dim, heads=heads, dim_head=dim_head,
                mlp_dim=dim * mlp_dim_ratio,
                dropout=dropout,
                stochastic_depth=sd_rates[i]
            ) for i in range(depth)
        ])

        assert len(route_layers) == len(keep_rates), "route_layers and keep_rates must match length."
        self.route_layers = set(route_layers)

        self.compressors = nn.ModuleDict()
        for li, kr in zip(route_layers, keep_rates):
            self.compressors[str(li)] = ConvRouteCompressor(
                dim=dim,
                keep_rate=kr,
                pool_hw=pool_hw,
                warmup_epochs=warmup_epochs,
                score_blend_alpha=score_blend_alpha
            )

        self.norm = nn.LayerNorm(dim)
        self.mlp_head = nn.Linear(dim, num_classes)

        self.apply(init_weights)

    def forward(self, img, epoch: int = 0):
        x = self.to_patch_embedding(img)  # [B,P,D]
        B, P, D = x.shape

        cls = repeat(self.cls_token, '1 1 d -> b 1 d', b=B)
        x = torch.cat([cls, x], dim=1)  # [B,1+P,D]
        x = x + self.pos_embedding[:, : (1 + P)]
        x = self.dropout(x)

        for i, blk in enumerate(self.blocks):
            x = blk(x)

            if i in self.route_layers:
                attn = blk.get_last_attn()
                cls_scores = attn[:, :, 0, 1:].mean(dim=1)

                if not hasattr(self, "_printed_convroute"):
                    self._printed_convroute = True
                    print(
                        f"[ConvRoute FIRST CALL] "
                        f"layer={i} | "
                        f"epoch={epoch} | "
                        f"x.shape={tuple(x.shape)} | "
                        f"cls_scores.shape={tuple(cls_scores.shape)} | "
                        f"keep_rate={self.compressors[str(i)].keep_rate}"
                    )

                x = self.compressors[str(i)](x, cls_scores, epoch=epoch)

        x = self.norm(x)
        cls_out = x[:, 0]
        return self.mlp_head(cls_out)







