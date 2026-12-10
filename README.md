# Scratch Diffusion Policy Benchmark on PushT

PyTorch による **Diffusion Policy（Vision-based）のフルスクラッチ実装**、および **推論速度（リアルタイム性）と精度のトレードオフ検証** を行うベンチマークリポジトリです。

<!-- 学習・評価完了後、Google Drive からダウンロードして GIF 化した動画を配置 -->
![Rollout Demo](assets/eval_v2_ddim_10.gif)

---

## Key Highlights

- **フルスクラッチ実装**: `ObservationEncoder`（ResNet18 + GroupNorm）、`ConditionalUnet1D`（FiLM Conditioning）、`EMAModel`（ウォームアップ付き）を外部ポリシーライブラリに頼らず実装。
- **系統的なデバッグと精度改善（v1 → v2）**: BatchNorm 残存による EMA 統計量不整合を特定・修正し、`GroupNorm` 化および `RandomCrop(84)`・学習ステップ拡充によって精度を改善。
- **学習パイプライン高速化**: PushT 全 25,650 フレームの `uint8` RAM キャッシュ（約 709 MB）と AMP（FP16）により、T4 GPU 上で 1 エポックあたり **約 140s → 約 25.7s（約 5.4 倍高速化）** を達成。
- **リアルタイム制御ベンチマーク**: DDIM 推論ステップ数（5 / 10 / 50）ごとの成功率・制御周波数（Hz）を定量計測。

---

## Architecture

| Component | Specification |
| :--- | :--- |
| **Dataset** | `lerobot/pusht` (206 episodes / 25,650 frames, 10 fps, 96×96 RGB + 2D state) |
| **Observation Encoder** | ResNet18 (`BatchNorm2d` → `GroupNorm(8)` 全20層置換) + `RandomCrop(84)` / `CenterCrop(84)` + 2D State 結合 (`514 × 2 = 1028 dim`) |
| **Noise Prediction Network** | `ConditionalUnet1D` with FiLM Conditioning (`obs_horizon=2`, `pred_horizon=16`, `action_horizon=8`) |
| **Diffusion Scheduler** | DDPM (Training: 100 steps) / DDIM (Inference: 5, 10, 50 steps) |
| **Optimization** | `AdamW` (`lr=1e-4`, `weight_decay=1e-6`), Warmup + Cosine Annealing, AMP (FP16 + GradScaler), EMA (`decay=0.995`) |

---

## Benchmark Results

### 1. DDIM Inference Steps: Accuracy vs. Real-Time Latency (v2, T4 GPU, 20 Episodes)

| DDIM Steps | Mean Max Score | Success Rate | Inference Latency | Control Frequency |
| :---: | :---: | :---: | :---: | :---: |
| **5** | `[TBD]` | `[TBD]%` | `[TBD] ms` | `[TBD] Hz` |
| **10** | `[TBD]` | `[TBD]%` | `[TBD] ms` | `[TBD] Hz` |
| **50** | `[TBD]` | `[TBD]%` | `[TBD] ms` | `[TBD] Hz` |

> **Takeaway**: `[TBD: 例 — DDIM 10 ステップは 50 ステップ比で約 4.4 倍高速（約 20 Hz）でありながら同等の成功率を維持し、リアルタイム制御とのバランスが最も優れている。]`

---

### 2. Ablation & Iterative Improvement (v1 vs. v2, DDIM 10 Steps, 20 Episodes)

| Version | Norm Layer | Augmentation | Epochs (Steps) | Time / Epoch (T4) | Mean Max Score | Success Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **v1 (Baseline)** | BatchNorm2d (bug) | None (96×96) | 50 (20,000) | ~140s | 0.5256 | 20.0% |
| **v2 (Improved)** | **GroupNorm (8)** | **RandomCrop(84)** | **250 (50,000)** | **~25.7s** | **`[TBD]`** | **`[TBD]%`** |
| **Official Ref (LeRobot)** | GroupNorm | RandomCrop(84) | — | — | `[TBD]` | `[TBD]%` |

#### Key Engineering Findings
1. **BatchNorm × EMA の不整合（v1 のボトルネック）**:
   初期実装では再帰置換のバグにより ResNet18 に `BatchNorm2d` が残存していた。`BatchNorm` の `running_mean / running_var` はオンラインモデルの出力分布から算出されるため、重みを移動平均した EMA モデルでの推論時に分布ズレが発生し、ロス低下に対して成功率が 20% で頭打ちになった。全 20 層を `GroupNorm` へ置換し、単体テストで `BN=0, GN=20` を検証した。
2. **データ読み込みボトルネックの解消**:
   `PyAV` による毎ステップの動画デコードが GPU 稼働率を圧迫していたため、起動時に全 25,650 フレームを `uint8` テンソルとして RAM キャッシュ（709.2 MB）する設計へ変更し、AMP（FP16）と組み合わせて 1 エポックの学習時間を約 5.4 倍短縮した。

---

## Project Structure

```text
mujoco-imitation-benchmark/
├── assets/                     # Rollout GIFs for README
├── scripts/
│   ├── train.py                # Training script (AMP, EMA, periodic checkpointing)
│   └── eval.py                 # PushT simulator rollout & latency benchmark
├── src/
│   ├── data/
│   │   └── pusht_dataset.py    # LeRobot PushT wrapper with RAM caching & Min-Max norm
│   └── models/
│       ├── vision_encoder.py   # ResNet18 (GroupNorm) + Crop + State fusion
│       ├── unet1d.py           # ConditionalUnet1D with FiLM conditioning
│       └── diffusion_policy.py # DDPM training loss & DDIM inference loop
└── tests/
    └── test_diffusion_policy.py # Unit tests (shapes, forward/backward, DDIM sampling)

cat << 'EOF' > src/data/pusht_dataset.py
import time
import torch
from torch.utils.data import DataLoader, Dataset

try:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
except ImportError:
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset


class PushTDataset(Dataset):
    """PushT データセットをRAMへ一括キャッシュして高速に供給するデータセット"""

    def __init__(
        self,
        repo_id: str = "lerobot/pusht",
        obs_horizon: int = 2,
        pred_horizon: int = 16,
        fps: int = 10,
        cache_in_ram: bool = True,
    ):
        super().__init__()
        self.obs_horizon = obs_horizon
        self.pred_horizon = pred_horizon
        self.cache_in_ram = cache_in_ram

        if not cache_in_ram:
            obs_deltas = [-(obs_horizon - 1 - i) / fps for i in range(obs_horizon)]
            action_deltas = [i / fps for i in range(pred_horizon)]
            self.dataset = LeRobotDataset(
                repo_id=repo_id,
                delta_timestamps={
                    "observation.image": obs_deltas,
                    "observation.state": obs_deltas,
                    "action": action_deltas,
                },
                video_backend="pyav",
            )
            stats = self.dataset.meta.stats
            self.state_min = torch.as_tensor(stats["observation.state"]["min"], dtype=torch.float32)
            self.state_max = torch.as_tensor(stats["observation.state"]["max"], dtype=torch.float32)
            self.action_min = torch.as_tensor(stats["action"]["min"], dtype=torch.float32)
            self.action_max = torch.as_tensor(stats["action"]["max"], dtype=torch.float32)
            return

        t0 = time.time()
        print("Caching PushT dataset into RAM (once per run)...")
        base_ds = LeRobotDataset(repo_id=repo_id, video_backend="pyav")
        stats = base_ds.meta.stats
        self.state_min = torch.as_tensor(stats["observation.state"]["min"], dtype=torch.float32)
        self.state_max = torch.as_tensor(stats["observation.state"]["max"], dtype=torch.float32)
        self.action_min = torch.as_tensor(stats["action"]["min"], dtype=torch.float32)
        self.action_max = torch.as_tensor(stats["action"]["max"], dtype=torch.float32)

        loader = DataLoader(base_ds, batch_size=256, shuffle=False, num_workers=2)
        all_imgs, all_states, all_actions, all_ep_ids = [], [], [], []
        for batch in loader:
            imgs_u8 = (batch["observation.image"] * 255.0).clamp(0, 255).to(torch.uint8)
            all_imgs.append(imgs_u8)
            all_states.append(batch["observation.state"].float())
            all_actions.append(batch["action"].float())
            all_ep_ids.append(batch["episode_index"].long().view(-1))

        self.images = torch.cat(all_imgs, dim=0)  # [N, 3, 96, 96] uint8 (~700MB)
        self.states = self.normalize(torch.cat(all_states, dim=0), self.state_min, self.state_max)
        self.actions = self.normalize(torch.cat(all_actions, dim=0), self.action_min, self.action_max)

        ep_ids = torch.cat(all_ep_ids, dim=0)
        n = len(ep_ids)
        self.ep_starts = torch.empty(n, dtype=torch.long)
        self.ep_ends = torch.empty(n, dtype=torch.long)
        start = 0
        for i in range(1, n + 1):
            if i == n or ep_ids[i].item() != ep_ids[start].item():
                self.ep_starts[start:i] = start
                self.ep_ends[start:i] = i - 1
                start = i

        print(
            f"Cached {n} frames in {time.time() - t0:.1f}s "
            f"(images RAM: {self.images.numel() / 1e6:.1f} MB)"
        )

    def normalize(self, x: torch.Tensor, x_min: torch.Tensor, x_max: torch.Tensor) -> torch.Tensor:
        x_min = x_min.to(x.device)
        x_max = x_max.to(x.device)
        denom = (x_max - x_min).clamp(min=1e-8)
        return 2.0 * (x - x_min) / denom - 1.0

    def __len__(self) -> int:
        return len(self.images) if self.cache_in_ram else len(self.dataset)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        if not self.cache_in_ram:
            item = self.dataset[idx]
            return {
                "images": item["observation.image"].float(),
                "states": self.normalize(item["observation.state"].float(), self.state_min, self.state_max),
                "actions": self.normalize(item["action"].float(), self.action_min, self.action_max),
            }

        ep_s = self.ep_starts[idx].item()
        ep_e = self.ep_ends[idx].item()
        obs_idx = [max(ep_s, idx - (self.obs_horizon - 1 - k)) for k in range(self.obs_horizon)]
        act_idx = [min(ep_e, idx + k) for k in range(self.pred_horizon)]

        return {
            "images": self.images[obs_idx].float() / 255.0,
            "states": self.states[obs_idx],
            "actions": self.actions[act_idx],
        }
