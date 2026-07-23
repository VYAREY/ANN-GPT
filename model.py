import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

class CausalSelfAttention(nn.Module):
    def __init__(self, embed_dim, n_heads):
        super().__init__()
        assert embed_dim % n_heads == 0

        self.c_attn = nn.Linear(embed_dim, 3 * embed_dim, bias=False)
        self.c_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        
        self.n_heads = n_heads
        self.embed_dim = embed_dim

    def forward(self, x):
        B, T, C = x.size()

        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.embed_dim, dim=2)

        k = k.view(B, T, self.n_heads, C // self.n_heads).transpose(1, 2)
        q = q.view(B, T, self.n_heads, C // self.n_heads).transpose(1, 2)
        v = v.view(B, T, self.n_heads, C // self.n_heads).transpose(1, 2)

        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        
        return self.c_proj(y)
    
class SwiGLUFFN(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()

        hidden_dim = int(8 * embed_dim / 3)
        hidden_dim = 256 * ((hidden_dim + 255) // 256) 

        self.gate_proj = nn.Linear(embed_dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(embed_dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, embed_dim, bias=False)

    def forward(self, x):

        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
    
class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, n_heads, block_size):
        super().__init__()
        self.attention = CausalSelfAttention(embed_dim, n_heads)
        self.ff = SwiGLUFFN(embed_dim)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

        mask = nn.Transformer.generate_square_subsequent_mask(block_size)
        self.register_buffer('mask', mask)

    def _forward(self, x):
        x = x + self.attention(self.norm1(x))

        x = x + self.ff(self.norm2(x))
        return x

    def forward(self, x):
        return checkpoint(self._forward, x, use_reentrant=False)
    
    


class GPT(nn.Module):
    def __init__(self, vocab_size, embed_dim, block_size, n_heads, n_layers):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.pos_embedding = nn.Embedding(block_size, embed_dim)

        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, n_heads, block_size)
            for _ in range(n_layers)
        ])

        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, vocab_size)
        self.head.weight = self.embedding.weight

        self.n_layers = n_layers
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            std = 0.02
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, x):
        positions = torch.arange(x.size(1), device=x.device)
        x = self.embedding(x) + self.pos_embedding(positions)

        for block in self.blocks:
            x = block(x)

        x = self.norm(x)
        return self.head(x)