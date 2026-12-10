import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.vision_encoder import ObservationEncoder
from src.models.unet1d import ConditionalUnet1D

class DiffusionPolicy(nn.Module):
    """ObservationEncoder + ConditionalUnet1D を統合した Diffusion Policy """
    def __init__(
        self,
        action_dim: int = 2,
        state_dim: int = 2,
        obs_horizon: int = 2,
        pred_horizon: int = 16,
        num_train_timesteps: int = 100,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.pred_horizon = pred_horizon
        self.num_train_timesteps = num_train_timesteps

        #画像と状態から特徴量を抽出するエンコーダー
        self.obs_encoder = ObservationEncoder(state_dim=state_dim, obs_horizon=obs_horizon)

        #ノイズ予測モデル (1D U-Net)
        self.noise_pred_net = ConditionalUnet1D(action_dim=action_dim,global_cond_dim=self.obs_encoder.output_dim)

        #ノイズスケジュール
        betas = torch.linspace(beta_start, beta_end, num_train_timesteps, dtype=torch.float32)
        alphas = 1-betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        
        # register_buffer に登録しておくと、model.to("cuda") したときに自動でGPUへ移動する
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)

    def compute_loss(
        self,
        images: torch.Tensor,
        states: torch.Tensor,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        """
        DDPM による学習用ロス計算
        入力:
            images:  [B, obs_horizon, 3, 96, 96]
            states:  [B, obs_horizon, 2]
            actions: [B, pred_horizon, 2] (お手本の行動列、[-1, 1] に正規化済み想定)
        出力:
            loss: スカラー（予測ノイズと正解ノイズの平均二乗誤差）
        """
        B = actions.shape[0]
        device = actions.device

        #1.観測から特徴ベクトルを作成
        obs_cond = self.obs_encoder(images, states)
        
        # 2. バッチごとにランダムな時刻 t (0 〜 T-1) と、正解ノイズを生成
        timesteps = torch.randint(0, self.num_train_timesteps, (B,), device=device).long()
        noise = torch.randn_like(actions)  # [B, 16, 2]

        #3.時刻tに応じた係数を取り出す
        alpha_bar = self.alphas_cumprod[timesteps].view(B, 1, 1)  # [B, 1, 1] に変形してブロードキャスト可能にする
        sqrt_alpha = torch.sqrt(alpha_bar)
        sqrt_one_minus_alpha_bar = torch.sqrt(1.0 - alpha_bar)

        #4.手本データにノイズを加える
        noisy_actions = sqrt_alpha * actions + sqrt_one_minus_alpha_bar * noise

        #5.U-Netによるノイズ予測モデルで損失を求める
        pred_noise = self.noise_pred_net(noisy_actions, timesteps, obs_cond)
        loss = F.mse_loss(pred_noise, noise)
        return loss


    @torch.no_grad()
    def predict_action(
        self,
        images: torch.Tensor,
        states: torch.Tensor,
        num_inference_steps: int = 10,
    ) -> torch.Tensor:
        """
        DDIM による行動推論
        入力:
            images: [B, obs_horizon, 3, 96, 96]
            states: [B, obs_horizon, 2]
            num_inference_steps: ノイズ除去を繰り返す回数（例: 5, 10, 50）
        出力:
            actions: [B, pred_horizon, 2]
        """
        B = images.shape[0]
        device = images.device

        #1.観測から特徴ベクトルを生成
        obs_cond = self.obs_encoder(images, states)

        #2.初期の行動をランダムに生成
        sample = torch.randn((B, self.pred_horizon, self.action_dim), device=device)

        #3. 間引いたタイムステップ列を作る
        step_indices = torch.linspace(
            self.num_train_timesteps - 1, 0, num_inference_steps, device=device, dtype=torch.long
        )

        #4.DDIMによるノイズ除去ループ
        for i in range(num_inference_steps):
            t_cur = step_indices[i]
            t_batch = torch.full((B,), t_cur, device= device, dtype = torch.long)

            #現在のノイズを予測
            pred_noise = self.noise_pred_net(sample, t_batch, obs_cond)

            #現在の累積係数を求める
            alpha_bar_t = self.alphas_cumprod[t_cur]

            #次の時刻による累積係数
            if i < num_inference_steps -1:
                t_pred = step_indices[i+1]
                alpha_bar_t_pred = self.alphas_cumprod[t_pred]
            else:
                alpha_bar_t_pred = torch.tensor(1.0, device=device)

            #現在の予測ノイズから正しい行動を推定
            pred_x0 = (sample - torch.sqrt(1.0-alpha_bar_t) * pred_noise) / torch.sqrt(alpha_bar_t)
            pred_x0 = pred_x0.clamp(min=-1.0, max=1.0)

            sample = (
                torch.sqrt(alpha_bar_t_pred) * pred_x0 + torch.sqrt(1.0 - alpha_bar_t_pred) * pred_noise
            )
        return sample
            