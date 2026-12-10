import torch
from torch.utils.data import Dataset

# LeRobot のバージョン差を吸収するためのインポート
try:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
except ImportError:
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset


class PushTDataset(Dataset):
    """LeRobot の PushT データセットを自作 Diffusion Policy 用に整形・正規化するラッパー"""

    def __init__(
        self,
        repo_id: str = "lerobot/pusht",
        obs_horizon: int = 2,
        pred_horizon: int = 16,
        fps: int = 10,
    ):
        super().__init__()
        self.obs_horizon = obs_horizon
        self.pred_horizon = pred_horizon

        # 1. 時間窓（delta_timestamps）の定義（PushT は 10fps = 0.1秒刻み）
        #    obs_horizon=2  -> [-0.1, 0.0]（1つ前と現在）
        #    pred_horizon=16 -> [0.0, 0.1, ..., 1.5]（現在から15ステップ先まで）
        obs_deltas = [-(obs_horizon - 1 - i) / fps for i in range(obs_horizon)]
        action_deltas = [i / fps for i in range(pred_horizon)]

        delta_timestamps = {
            "observation.image": obs_deltas,
            "observation.state": obs_deltas,
            "action": action_deltas,
        }

        # 2. LeRobotDataset を読み込み
        self.dataset = LeRobotDataset(
            repo_id=repo_id,
            delta_timestamps=delta_timestamps,
            video_backend="pyav",
        )

        # 3. 統計情報（meta.stats）から状態と行動の min / max を取得
        stats = self.dataset.meta.stats
        self.state_min = torch.as_tensor(stats["observation.state"]["min"], dtype=torch.float32)
        self.state_max = torch.as_tensor(stats["observation.state"]["max"], dtype=torch.float32)
        self.action_min = torch.as_tensor(stats["action"]["min"], dtype=torch.float32)
        self.action_max = torch.as_tensor(stats["action"]["max"], dtype=torch.float32)

    def normalize(self, x: torch.Tensor, x_min: torch.Tensor, x_max: torch.Tensor) -> torch.Tensor:
        """[x_min, x_max] の値を [-1, 1] に Min-Max 正規化する"""
        x_min = x_min.to(x.device)
        x_max = x_max.to(x.device)
        denom = (x_max - x_min).clamp(min=1e-8)
        return 2.0 * (x - x_min) / denom - 1.0

    def unnormalize_action(self, action_norm: torch.Tensor) -> torch.Tensor:
        """[-1, 1] の予測行動を元の座標スケール（0〜512）へ戻す"""
        a_min = self.action_min.to(action_norm.device)
        a_max = self.action_max.to(action_norm.device)
        return (action_norm + 1.0) * 0.5 * (a_max - a_min) + a_min

    def normalize_state(self, state: torch.Tensor) -> torch.Tensor:
        """推論時にシミュレータから得た現在位置を [-1, 1] に正規化する"""
        return self.normalize(state, self.state_min, self.state_max)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = self.dataset[idx]

        # 画像は LeRobotDataset 側で [obs_horizon, 3, 96, 96] の [0.0, 1.0] float として返る
        images = item["observation.image"].float()

        # 状態 [obs_horizon, 2] と 行動 [pred_horizon, 2] を [-1, 1] に正規化
        states = self.normalize(item["observation.state"].float(), self.state_min, self.state_max)
        actions = self.normalize(item["action"].float(), self.action_min, self.action_max)

        return {
            "images": images,
            "states": states,
            "actions": actions,
        }
