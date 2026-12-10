import math
import torch
import torch.nn as nn

class SinusoidalPosEmb(nn.Module):
    """ノイズの段階 t (整数) を、サイン・コサインの波ベクトルに変換する層"""
    def __init__(self, dim:int):
        super().__init__()
        self.dim = dim

    def forward(self, x:torch.Tensor) -> torch.Tensor:
        device = x.device
        half_dim = self.dim//2
        emb = math.log(10000) /(half_dim-1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb [None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb

class Conv1dBlock(nn.Module):
    """時間軸方向の畳み込み + 正規化 + 活性化"""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 5, n_groups: int = 8):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size // 2),
            nn.GroupNorm(n_groups, out_channels),
            nn.Mish(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)

class ConditionalResidualBlock1D(nn.Module):
    """条件(画像+時刻)を FiLM で注入する 1D 残差ブロック"""
    def __init__(self, in_channels: int, out_channels: int, cond_dim:int, kernel_size: int=5):
        super().__init__()
        self.conv1 = Conv1dBlock(in_channels, out_channels, kernel_size)
        self.conv2 = Conv1dBlock(out_channels, out_channels, kernel_size)

        #条件ベクトルからscale(倍率)とbias(足し算)の二つを作る層
        self.cond_encoder=nn.Sequential(
            nn.Mish(),
            nn.Linear(cond_dim, out_channels*2)
        )

        #入力の出力が違う時だけチャンネル数を合わせる
        self.residual_conv =(
            nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
        )

    def forward(self, x:torch.Tensor, cond:torch.Tensor) -> torch.Tensor:
        #一回目の畳み込み
        out = self.conv1(x)

        #FiLMによる条件注入: condからscaleとbias をつくり、outを変形する
        embed = self.cond_encoder(cond)
        scale, bias = embed.chunk(2, dim=-1)
        out = scale.unsqueeze(-1) * out + bias.unsqueeze(-1)

        #二回目の畳み込み＋元の入力を足す（残差接続）
        out = self.conv2(out)
        out += self.residual_conv(x)
        return out

class ConditionalUnet1D(nn.Module):
    """Diffusion Policy のノイズ予測モデル (1D U-Net)"""

    def __init__(
        self,
        action_dim: int = 2,
        global_cond_dim: int = 1028,
        diffusion_step_embed_dim: int = 128,
        down_dims: tuple = (64, 128, 256),
        ):
        super().__init__()
        dset = diffusion_step_embed_dim

        #1.時刻ｔをベクトルに変換する
        self.difussion_step_embed_dim = nn.Sequential (
            SinusoidalPosEmb(dset),
            nn.Linear(dset, dset*4),
            nn.Mish(),
            nn.Linear(dset*4, dset),
        )
        cond_dim = dset + global_cond_dim

        #2.Encoder
        self.down1 = ConditionalResidualBlock1D(action_dim, down_dims[0], cond_dim)
        self.downsample1 = nn.Conv1d(down_dims[0], down_dims[0], kernel_size = 3, stride=2, padding=1)

        #3.Encoder
        self.down2 = ConditionalResidualBlock1D(down_dims[0], down_dims[1], cond_dim)
        self.downsample2 = nn.Conv1d(down_dims[1], down_dims[1], kernel_size=3, stride=2, padding=1)


        #4.Mid
        self.mid1 = ConditionalResidualBlock1D(down_dims[1], down_dims[2], cond_dim)
        self.mid2 = ConditionalResidualBlock1D(down_dims[2], down_dims[2], cond_dim)

        # 5. Decoder (上り坂: 時間方向を2倍ずつ戻しながら、下り坂の特徴を合体)
        self.upsample2 = nn.ConvTranspose1d(down_dims[2], down_dims[1], kernel_size=4, stride=2, padding=1)
        self.up2 = ConditionalResidualBlock1D(down_dims[1] * 2, down_dims[1], cond_dim)

        self.upsample1 = nn.ConvTranspose1d(down_dims[1], down_dims[0], kernel_size=4, stride=2, padding=1)
        self.up1 = ConditionalResidualBlock1D(down_dims[0] * 2, down_dims[0], cond_dim)

        # 6. 出力層 (チャンネル数を action_dim=2 に戻す)
        self.final_conv = nn.Sequential(
            Conv1dBlock(down_dims[0], down_dims[0]),
            nn.Conv1d(down_dims[0], action_dim, kernel_size=1),
        )

    def forward(
            self,
            sample: torch.Tensor,
            timestep: torch.Tensor,
            global_cond: torch.Tensor,
    ) -> torch.Tensor:
        """
        入力:
            sample:      [B, T, action_dim]       (ノイズの乗った行動列。例: [B, 16, 2])
            timestep:    [B]                      (ノイズの段階 t。例: [0〜99の整数])
            global_cond: [B, global_cond_dim]     (部品①の出力。例: [B, 1028])
        出力:
            predicted_noise: [B, T, action_dim]   (予測したノイズ。入力と同じ形)
        """
        # Conv1d は [B, チャンネル, 時間] の順を要求するため、次元を入れ替える
        x = sample.permute(0, 2, 1)  # [B, 2, 16]

        # 時刻 t をベクトル化し、観測特徴と横に連結する
        time_emb = self.difussion_step_embed_dim(timestep)         # [B, 128]
        cond = torch.cat([time_emb, global_cond], dim=-1)        # [B, 1156]

        # --- Encoder (下り坂) ---
        h1 = self.down1(x, cond)        # [B, 64, 16]  <- スキップ接続用に保存
        x = self.downsample1(h1)        # [B, 64, 8]

        h2 = self.down2(x, cond)        # [B, 128, 8]  <- スキップ接続用に保存
        x = self.downsample2(h2)        # [B, 128, 4]

        # --- Mid (底) ---
        x = self.mid1(x, cond)          # [B, 256, 4]
        x = self.mid2(x, cond)          # [B, 256, 4]

        # --- Decoder (上り坂) ---
        x = self.upsample2(x)           # [B, 128, 8]
        x = torch.cat([x, h2], dim=1)   # [B, 256, 8]  (h2 をチャンネル方向に合体)
        x = self.up2(x, cond)           # [B, 128, 8]

        x = self.upsample1(x)           # [B, 64, 16]
        x = torch.cat([x, h1], dim=1)   # [B, 128, 16] (h1 をチャンネル方向に合体)
        x = self.up1(x, cond)           # [B, 64, 16]

        # --- 出力 ---
        x = self.final_conv(x)          # [B, 2, 16]

        # 元の形 [B, 時間, チャンネル] に戻して返す
        return x.permute(0, 2, 1)       # [B, 16, 2]