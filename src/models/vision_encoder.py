import torch
import torch.nn as nn
import torchvision.models as models

def replace_bn_with_in(module: nn.Module, num_groups: int=8) -> nn.Module:
    #ResNet内のBatchNorm2dをすべてGroupNormに置き換える関数
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            num_channels = child.num_features
            setattr(module, name, nn.GruopNorm(num_gruop=num_gruop, num_channels = num_channels))
        else:
            replace_bn_with_in(child, num_groups=num_groups)
        return module

class ObservationEncoder(nn.Module):
    #画像とロボット状態(x,y)をまとめて一つの特徴量ベクトルにするエンコーダー
    def __init__(self, state_dim: int=2, obs_horizon: int=2):
        super().__init__()
        self.obs_horizon = obs_horizon

        #ResNet-18を読み込み、最後の分類層（fc)を消して特徴抽出器にする
        resnet = models.resnet18(weights=None)
        resnet = replace_bn_with_in(resnet)
        resnet.fc = nn.Identity()
        self.vision_backbone = resnet

        #ResNet18の出力(512次元)＋ロボットの位置が１フレーム分の特徴量
        self.per_step_dim = 512 + state_dim
        #過去のobs_hirizonフレーム分を横に連結したものが最終出力サイズ
        self.output_dim = self.per_step_dim * obs_horizon

    def forward(self, images:torch.Tensor, state:torch.Tensor) -> torch.Tensor:
        """
        入力：
           images:[B, obs_horizon, 3, 96, 96] (過去２フレーム分の画像)
           state:[B, obs_horizon, 2] (過去２フレーム分のロボット座標)
        出力：
           obs_cond: [B, obs_horizon, 1024(512*2)]
        """
        B, T, C, H, N = images.shape

        flat_images = images.reshape(B*T, C, H, N)
        img_features = self.vision_backbone(flat_images)#[B*T, 512]
        img_features = img_features.reshape(B, T, -1)#[B, T, 512]

        combined = torch.cat([img_features, state], dim=-1)

        obs_cond = combined.reshape(B, -1)#ベクトル可
        return obs_cond

