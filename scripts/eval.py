import argparse
from collections import deque
import os
import time

import gymnasium as gym
import numpy as np
import torch

import gym_pusht

from src.models.diffusion_policy import DiffusionPolicy

def normalize(x: torch.Tensor, x_min: torch.Tensor, x_max: torch.Tensor) -> torch.Tensor:
    """[x_min, x_max] の値を [-1, 1] に Min-Max 正規化する"""
    x_min = x_min.to(x.device)
    x_max = x_max.to(x.device)
    denom = (x_max - x_min).clamp(min=1e-8)
    return 2.0 * (x - x_min) / denom - 1.0

def unnormalize(x_norm: torch.Tensor, x_min: torch.Tensor, x_max: torch.Tensor) -> torch.Tensor:
    return (x_norm + 1.0) * 0.5 * (x_max - x_min) + x_min

def preprocess_obs(obs: dict, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """gym_pusht の観測辞書をモデル入力用のテンソルへ変換する"""
    # pixels: [H, W, 3] uint8 -> [3, H, W] float32 [0.0, 1.0]
    img = torch.from_numpy(obs["pixels"]).permute(2, 0, 1).float().to(device) / 255.0
    # agent_pos: [2] float32
    state = torch.as_tensor(obs["agent_pos"], dtype=torch.float32, device=device)
    return img, state


def save_video(frames: list[np.ndarray], path: str, fps: int = 10) -> None:
    try:
        import imageio.v2 as imageio

        imageio.mimsave(path, frames, fps=fps)
        print(f"Rollout video saved to: {path}")
    except ImportError:
        print("Warning: imageio が未インストールのため動画保存をスキップしました。")

@torch.no_grad()
def evaluate(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    #チェックポイントのロード
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    cfg = ckpt.get("config", {})
    obs_horizon = cfg.get("obs_horizon", 2)
    pred_horizon = cfg.get("pred_horizon", 16)
    num_train_timesteps = cfg.get("num_train_timesteps", 100)

    policy = DiffusionPolicy(
        action_dim=2,
        state_dim=2,
        obs_horizon=obs_horizon,
        pred_horizon=pred_horizon,
        num_train_timesteps=num_train_timesteps,
    ).to(device)

    state_dict = ckpt["ema_state_dict"] if args.use_ema else ckpt["model_state_dict"]
    policy.load_state_dict(state_dict)
    policy.eval()

    stats = ckpt["stats"]
    state_min = stats["state_min"].to(device)
    state_max = stats["state_max"].to(device)
    action_min = stats["action_min"].to(device)
    action_max = stats["action_max"].to(device)

    # 2. PushT 環境の作成
    env = gym.make(
        "gym_pusht/PushT-v0",
        obs_type="pixels_agent_pos",
        render_mode="rgb_array",
        max_episode_steps=args.max_steps,
    )

    max_rewards = []#各エピソードの最大報酬
    successes = []#各エピソードの成功/失敗
    inference_times_ms = []#推論にかかった時間
    recorded_frames = []#動画用のフレーム

    #エピソード評価ループ
    for episode in range(args.num_episodes):
        obs, _ = env.reset(seed=args.seed + episode)
        img, state = preprocess_obs(obs, device)

        img_queue = deque([img] * obs_horizon, maxlen=obs_horizon)
        state_queue = deque([state] * obs_horizon, maxlen=obs_horizon)

        ep_rewards = []
        done = False

        if episode == 0 and args.video_path:
            recorded_frames.append(env.render())

        while not done:
            # [1, obs_horizon, 3, 96, 96] と [1, obs_horizon, 2] を作成
            images_t = torch.stack(list(img_queue), dim=0).unsqueeze(0)
            states_t = torch.stack(list(state_queue), dim=0).unsqueeze(0)
            states_norm = normalize(states_t, state_min, state_max)

            # DDIM 推論とレイテンシ計測
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            pred_actions_norm = policy.predict_action(
                images_t,
                states_norm,
                num_inference_steps=args.num_inference_steps,
            )

            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            inference_times_ms.append((t1 - t0) * 1000.0)

            # 逆正規化して実行ホライズン（action_horizon）分だけ実行
            pred_actions = unnormalize(pred_actions_norm.squeeze(0), action_min, action_max)
            actions_to_exec = pred_actions[: args.action_horizon].cpu().numpy()

            for act in actions_to_exec:
                obs, reward, terminated, truncated, _ = env.step(act)
                ep_rewards.append(float(reward))

                if episode == 0 and args.video_path:
                    recorded_frames.append(env.render())

                img, state = preprocess_obs(obs, device)
                img_queue.append(img)
                state_queue.append(state)

                if terminated or truncated:
                    done = True
                    break
        ep_max_reward = max(ep_rewards) if ep_rewards else 0.0
        is_success = ep_max_reward >= 0.95
        max_rewards.append(ep_max_reward)
        successes.append(float(is_success))
        print(
            f"[Episode {episode + 1}/{args.num_episodes}] "
            f"max_score={ep_max_reward:.4f}, success={is_success}"
        )

    env.close()

    # 4. 集計結果の出力と動画保存
    mean_score = float(np.mean(max_rewards))
    success_rate = float(np.mean(successes)) * 100.0
    mean_latency = float(np.mean(inference_times_ms))
    control_hz = 1000.0 / max(mean_latency, 1e-6)

    print("\n=== Evaluation Summary ===")
    print(f"Checkpoint        : {args.checkpoint} (EMA={args.use_ema})")
    print(f"DDIM Steps        : {args.num_inference_steps}")
    print(f"Episodes          : {args.num_episodes}")
    print(f"Mean Max Score    : {mean_score:.4f}")
    print(f"Success Rate      : {success_rate:.1f}%")
    print(f"Inference Latency : {mean_latency:.2f} ms / call ({control_hz:.1f} Hz)")

    if args.video_path and recorded_frames:
        os.makedirs(os.path.dirname(args.video_path) or ".", exist_ok=True)
        save_video(recorded_frames, args.video_path, fps=10)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate scratch Diffusion Policy on PushT")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/diffusion_policy_pusht.pt")
    parser.add_argument("--num-episodes", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--action-horizon", type=int, default=8)
    parser.add_argument("--num-inference-steps", type=int, default=10)
    parser.add_argument("--use-ema", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--video-path", type=str, default="outputs/eval_scratch_dp.mp4")
    args = parser.parse_args()

    evaluate(args)