import argparse
import copy
import os
import time

import torch
from torch.utils.data import DataLoader

from src.data.pusht_dataset import PushTDataset
from src.models.diffusion_policy import DiffusionPolicy

class EMAModel:
    """モデルの重みの指数移動平均 (EMA) を保持・更新するクラス"""
    def __init__(self, model: torch.nn.Module, decay: float = 0.995):
        self.decay = decay
        self.ema_model = copy.deepcopy(model)
        self.ema_model.eval()

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        for ema_p, p in zip(self.ema_model.parameters(), model.parameters()):
            ema_p.data.mul_(self.decay).add_(p.data, alpha=1.0 - self.decay)
        for ema_b, b in zip(self.ema_model.buffers(), model.buffers()):
            ema_b.data.copy_(b.data)


def train(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. データセットとデータローダの準備
    dataset = PushTDataset(
        repo_id=args.repo_id,
        obs_horizon=args.obs_horizon,
        pred_horizon=args.pred_horizon,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )

    # 2. モデル・EMA・最適化器・スケジューラの準備
    policy = DiffusionPolicy(
        action_dim=2,
        state_dim=2,
        obs_horizon=args.obs_horizon,
        pred_horizon=args.pred_horizon,
        num_train_timesteps=args.num_train_timesteps,
    ).to(device)

    ema = EMAModel(policy, decay=args.ema_decay)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=1e-6)

    total_steps = args.max_steps if args.max_steps > 0 else len(dataloader) * args.epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(total_steps, 1))

    # 3. 学習ループ
    os.makedirs(args.save_dir, exist_ok=True)
    global_step = 0
    start_time = time.time()

    policy.train()
    for epoch in range(1, args.epochs + 1):
        epoch_loss = 0.0
        steps_in_epoch = 0

        for batch in dataloader:
            images = batch["images"].to(device, non_blocking=True)
            states = batch["states"].to(device, non_blocking=True)
            actions = batch["actions"].to(device, non_blocking=True)

            # ロス計算と逆伝播
            loss = policy.compute_loss(images, states, actions)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            # EMA の更新
            ema.update(policy)

            global_step += 1
            steps_in_epoch += 1
            epoch_loss += loss.item()

            if global_step % args.log_every == 0:
                elapsed = time.time() - start_time
                lr_now = scheduler.get_last_lr()[0]
                print(
                    f"[Epoch {epoch}/{args.epochs} | Step {global_step}/{total_steps}] "
                    f"loss={loss.item():.4f}, lr={lr_now:.2e}, elapsed={elapsed:.1f}s"
                )

            if args.max_steps > 0 and global_step >= args.max_steps:
                break

        avg_loss = epoch_loss / max(steps_in_epoch, 1)
        print(f"--- Epoch {epoch} finished | avg_loss={avg_loss:.4f} ---")


        os.makedirs(args.save_dir, exist_ok=True)
        save_path = os.path.join(args.save_dir, "diffusion_policy_pusht.pt")
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": policy.state_dict(),
            "ema_state_dict": ema.ema_model.state_dict(),
            "stats": dataset.stats,
            "config": {
                "obs_horizon": args.obs_horizon,
                "pred_horizon": args.pred_horizon,
                "num_train_timesteps": args.num_train_timesteps,
            },
        }
        torch.save(checkpoint, save_path)
        print(f"Checkpoint saved to: {save_path}")

        if args.max_steps > 0 and global_step >= args.max_steps:
            break

    # 4. チェックポイント保存（推論時に必要な統計情報も同梱する）
    save_path = os.path.join(args.save_dir, "diffusion_policy_pusht.pt")
    torch.save(
        {
            "model_state_dict": policy.state_dict(),
            "ema_state_dict": ema.ema_model.state_dict(),
            "stats": {
                "state_min": dataset.state_min.cpu(),
                "state_max": dataset.state_max.cpu(),
                "action_min": dataset.action_min.cpu(),
                "action_max": dataset.action_max.cpu(),
            },
            "config": vars(args),
            "global_step": global_step,
        },
        save_path,
    )
    print(f"Checkpoint saved to: {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train scratch Diffusion Policy on PushT")
    parser.add_argument("--repo-id", type=str, default="lerobot/pusht")
    parser.add_argument("--obs-horizon", type=int, default=2)
    parser.add_argument("--pred-horizon", type=int, default=16)
    parser.add_argument("--num-train-timesteps", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--max-steps", type=int, default=0, help="0より大きい場合は指定ステップで終了（動作確認用）")
    parser.add_argument("--save-dir", type=str, default="checkpoints")
    args = parser.parse_args()

    train(args)