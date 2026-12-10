import torch

from src.models.vision_encoder import ObservationEncoder
from src.models.unet1d import ConditionalUnet1D
from src.models.diffusion_policy import DiffusionPolicy


def test_model_shapes():
    """各モジュール（Encoder / U-Net / Policy）の入出力テンソル形状を確認"""
    B, obs_h, pred_h = 4, 2, 16
    images = torch.randn(B, obs_h, 3, 96, 96)
    states = torch.randn(B, obs_h, 2)
    noisy_actions = torch.randn(B, pred_h, 2)
    timesteps = torch.randint(0, 100, (B,))

    encoder = ObservationEncoder(state_dim=2, obs_horizon=obs_h)
    cond = encoder(images, states)
    assert cond.shape == (B, 1028)

    unet = ConditionalUnet1D(action_dim=2, global_cond_dim=encoder.output_dim)
    pred_noise = unet(noisy_actions, timesteps, cond)
    assert pred_noise.shape == (B, pred_h, 2)


def test_gradients_flow():
    """compute_loss -> backward() で全パラメータに正常な勾配が流れるか確認"""
    torch.manual_seed(0)
    policy = DiffusionPolicy()
    images = torch.randn(2, 2, 3, 96, 96)
    states = torch.randn(2, 2, 2)
    actions = torch.empty(2, 16, 2).uniform_(-1.0, 1.0)

    loss = policy.compute_loss(images, states, actions)
    assert torch.isfinite(loss), "Loss contains NaN or Inf"
    loss.backward()

    for name, param in policy.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Gradient is None for {name}"
            assert torch.isfinite(param.grad).all(), f"Gradient has NaN/Inf in {name}"


def test_ddim_inference():
    """DDIM推論でステップ数を変えても出力形状と値域 [-1, 1] が保たれるか確認"""
    policy = DiffusionPolicy()
    policy.eval()
    images = torch.randn(2, 2, 3, 96, 96)
    states = torch.randn(2, 2, 2)

    for steps in (5, 10):
        pred = policy.predict_action(images, states, num_inference_steps=steps)
        assert pred.shape == (2, 16, 2)
        assert torch.isfinite(pred).all()
        assert pred.min().item() >= -1.0 - 1e-5
        assert pred.max().item() <= 1.0 + 1e-5


def test_overfit_single_batch():
    """固定した1バッチ（時刻とノイズも固定）に対して過学習でき、ロスが十分に下がるか確認"""
    torch.manual_seed(42)
    policy = DiffusionPolicy(num_train_timesteps=100)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-3)

    # 入力・時刻・正解ノイズをすべて固定した1バッチ（B=2）
    images = torch.randn(2, 2, 3, 96, 96)
    states = torch.empty(2, 2, 2).uniform_(-1.0, 1.0)
    actions = torch.empty(2, 16, 2).uniform_(-1.0, 1.0)
    timesteps = torch.tensor([10, 50], dtype=torch.long)
    noise = torch.randn_like(actions)

    alpha_bar = policy.alphas_cumprod[timesteps].view(2, 1, 1)
    noisy_actions = torch.sqrt(alpha_bar) * actions + torch.sqrt(1.0 - alpha_bar) * noise

    policy.train()
    losses = []
    for _ in range(60):
        obs_cond = policy.obs_encoder(images, states)
        pred_noise = policy.noise_pred_net(noisy_actions, timesteps, obs_cond)
        loss = torch.nn.functional.mse_loss(pred_noise, noise)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1.0)
        optimizer.step()
        losses.append(loss.item())

    init_loss = losses[0]
    final_loss = losses[-1]
    assert final_loss < init_loss * 0.1, (
        f"Failed to overfit single batch: init_loss={init_loss:.4f}, final_loss={final_loss:.4f}"
    )
