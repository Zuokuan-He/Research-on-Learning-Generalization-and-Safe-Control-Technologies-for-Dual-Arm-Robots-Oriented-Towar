
import torch
import torch.nn as nn
import torch.nn.functional as F

class SlotAttention(nn.Module):
    def __init__(self, num_slots, dim, iters=3, eps=1e-8, hidden_size=128):
        super().__init__()
        self.num_slots = num_slots
        self.iters = iters
        self.eps = eps
        self.scale = dim ** -0.5

        self.slots_mu = nn.Parameter(torch.randn(1, 1, dim))
        self.slots_sigma = nn.Parameter(torch.abs(torch.randn(1, 1, dim)))

        self.to_q = nn.Linear(dim, dim, bias=False)
        # 2 代表加入位置信息
        self.to_k = nn.Linear(dim + 2, dim, bias=False)
        self.to_v = nn.Linear(dim + 2, dim, bias=False)

        self.gru = nn.GRUCell(dim, dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, dim)
        )
        # 2 代表加入位置信息
        self.norm_input = nn.LayerNorm(dim + 2)
        self.norm_slots = nn.LayerNorm(dim)
        self.norm_pre_ff = nn.LayerNorm(dim)

    def forward(self, inputs):
        """
            Args:
                inputs: Tensor of shape [B, N, D], where N = H x W (flattened image features)
            Returns:
                slots: [B, num_slots, D]
        """
        B, N, D = inputs.shape


        # === 添加 2D 位置编码 ===
        H = W = int(N ** 0.5)
        assert H * W == N, f"输入 token 数 {N} 不是正方形 patch，当前不支持非方形位置编码"

        # 构造 meshgrid: [-1,1] 范围内均匀分布的 x,y
        device = inputs.device
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, H, device=device),
            torch.linspace(-1, 1, W, device=device),
            indexing='ij'
        )
        pos = torch.stack([xx, yy], dim=-1).view(1, N, 2)  # [1, N, 2]
        pos = pos.expand(B, -1, -1)  # [B, N, 2]

        # 拼接位置信息到输入向量： [B, N, D+2]
        inputs = torch.cat([inputs, pos], dim=-1)

        inputs = self.norm_input(inputs)

        # Initialize slots
        mu = self.slots_mu.expand(B, self.num_slots, -1)
        sigma = self.slots_sigma.expand(B, self.num_slots, -1)
        slots = torch.randn_like(mu) * sigma + mu

        k = self.to_k(inputs)
        v = self.to_v(inputs)

        for _ in range(self.iters):
            slots_prev = slots
            slots_norm = self.norm_slots(slots)
            q = self.to_q(slots_norm)

            attn_logits = torch.einsum('bid,bjd->bij', q, k) * self.scale
            attn = F.softmax(attn_logits, dim=-1) + self.eps
            attn = attn / attn.sum(dim=-1, keepdim=True)

            updates = torch.einsum('bjd,bij->bid', v, attn)

            slots = self.gru(
                updates.reshape(-1, D),
                slots_prev.reshape(-1, D)
            )
            slots = slots.reshape(B, -1, D)
            slots = slots + self.mlp(self.norm_pre_ff(slots))

        return slots
    
class SlotBroadcastDecoder(nn.Module):
    def __init__(self, slot_dim, resolution=(96, 96), hidden_dims=[64, 64, 64], out_channels=3):
        super().__init__()
        self.resolution = resolution
        self.slot_dim = slot_dim
        self.out_channels = out_channels

        self.input_dim = slot_dim + 2  # slot + positional encoding
        decoder_layers = []
        in_dim = self.input_dim
        for h_dim in hidden_dims:
            decoder_layers.append(nn.Conv2d(in_dim, h_dim, kernel_size=5, padding=2))
            decoder_layers.append(nn.ReLU())
            in_dim = h_dim

        self.decoder_cnn = nn.Sequential(*decoder_layers)
        self.output_layer = nn.Conv2d(in_dim, out_channels + 1, kernel_size=3, padding=1)  # +1 for alpha

    def forward(self, slots):
        B, N, D = slots.shape
        H, W = self.resolution
        device = slots.device

        # Create 2D positional encoding grid
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, H, device=device),
            torch.linspace(-1, 1, W, device=device),
            indexing='ij'
        )
        grid = torch.stack([xx, yy], dim=0).unsqueeze(0).unsqueeze(0)  # [1,1,2,H,W]
        grid = grid.expand(B, N, -1, -1, -1)  # [B,N,2,H,W]

        # Expand slots: [B, N, D] → [B, N, D, H, W]
        slots = slots.view(B, N, D, 1, 1).expand(-1, -1, -1, H, W)

        x = torch.cat([slots, grid], dim=2)  # [B,N,D+2,H,W]
        x = x.view(B * N, D + 2, H, W)

        x = self.decoder_cnn(x)  # [B*N, hidden, H, W]
        out = self.output_layer(x)  # [B*N, 4, H, W] (RGB+alpha)

        out = out.view(B, N, self.out_channels + 1, H, W)
        recons = out[:, :, :self.out_channels, :, :]  # [B, N, C, H, W]
        masks = out[:, :, -1:, :, :]  # [B, N, 1, H, W]
        masks = F.softmax(masks, dim=1)  # across slots

        masks = masks.squeeze(2)  # [B, N, H, W]

        # recons	[B, N_slots, 3, H, W]	每个 slot 预测的 RGB 图
        # masks	[B, N_slots, H, W]	每个 slot 的注意力 mask
        return masks, recons