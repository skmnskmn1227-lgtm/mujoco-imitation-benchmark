# PushT タスクにおけるスクラッチ Diffusion Policy ベンチマーク

PyTorch による **Diffusion Policy（Vision-based）のフルスクラッチ実装**、および **推論速度（リアルタイム性）と精度のトレードオフ検証** を行うベンチマークリポジトリです。

![ロールアウトデモ](assets/eval_v2_ddim_10.gif)

---

## 主な特徴

- **フルスクラッチ実装**：`ObservationEncoder`（ResNet18 + GroupNorm）、`ConditionalUnet1D`（FiLM Conditioning）、`EMAModel`（ウォームアップ付き）を外部ポリシーライブラリに頼らず実装。
- **系統的なデバッグと精度改善（v1 → v2）**：BatchNorm 残存による EMA 統計量不整合を特定・修正し、`GroupNorm(8)` 化および `RandomCrop(84)`・学習ステップ拡充によって、DDIM 10 ステップの成功率を **20.0% → 85.0%（平均最高スコア 0.5256 → 0.9623）**、DDIM 5 ステップでは **90.0%** へ改善。
- **学習パイプラインの高速化**：PushT 全 25,650 フレームの `uint8` RAM キャッシュ（約 709 MB）と AMP（FP16）により、T4 GPU 上で 1 エポックあたり **約 140 秒 → 約 25.7 秒（約 5.4 倍高速化）** を達成。
- **リアルタイム制御ベンチマーク**：DDIM 推論ステップ数（5 / 10 / 50）ごとの成功率・制御周波数（Hz）を定量計測し、50 ステップ比 **最大 7.9 倍高速（33.9 Hz）** でも高精度を維持できることを確認。

---

## アーキテクチャ

| コンポーネント | 仕様 |
| :--- | :--- |
| **データセット** | `lerobot/pusht`（206 エピソード / 25,650 フレーム、10 fps、96×96 RGB + 2次元座標） |
| **観測エンコーダ** | ResNet18（`BatchNorm2d` → `GroupNorm(8)` 全20層置換）+ `RandomCrop(84)` / `CenterCrop(84)` + ImageNet 正規化 + 2次元状態結合（`514 × 2 = 1028 次元`） |
| **ノイズ予測ネットワーク** | `ConditionalUnet1D` + FiLM Conditioning（`obs_horizon=2`, `pred_horizon=16`, `action_horizon=8`） |
| **拡散スケジューラ** | DDPM（学習時：100 ステップ） / DDIM（推論時：5, 10, 50 ステップ） |
| **最適化・学習設定** | `AdamW`（`lr=1e-4`, `weight_decay=1e-6`）、Warmup + Cosine Annealing、AMP（FP16 + GradScaler）、EMA（`decay=0.995`） |

---

## ベンチマーク結果

### 1. DDIM 推論ステップ数ごとの精度とリアルタイム性（v2、T4 GPU、20 エピソード）

| DDIM ステップ数 | 平均最高スコア | 成功率 | 推論レイテンシ | 制御周波数 | 50 ステップ比の速度 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **5** | 0.9194 | **90.0%** | **29.53 ms** | **33.9 Hz** | **約 7.9 倍** |
| **10** | **0.9623** | 85.0% | 52.27 ms | 19.1 Hz | **約 4.5 倍** |
| **50** | 0.9505 | 85.0% | 233.14 ms | 4.3 Hz | 1.0 倍 |

> **考察**：DDIM 10 ステップは 50 ステップ比で **約 4.5 倍高速（19.1 Hz）** かつ平均最高スコアが最高（**0.9623**、20 エピソード中 16 回が満点 `1.0000`、未達のうち 2 回も `0.9448` / `0.9436` と閾値直前）となった。さらに DDIM 5 ステップでは **約 7.9 倍高速（33.9 Hz）** なまま **90.0%** の成功率を維持しており、リアルタイム制御要件に応じて 5〜10 ステップを選択するのが最もバランスが良い。

---

### 2. 精度改善とアブレーション検証（v1 vs. v2、DDIM 10 ステップ、20 エピソード）

| バージョン | 正規化層 | データ拡張 | エポック数（ステップ数） | 学習時間 / エポック（T4） | 平均最高スコア | 成功率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **v1（初期実装）** | BatchNorm2d（バグ） | なし（96×96） | 50（20,000） | 約 140 秒 | 0.5256 | 20.0% |
| **v2（改善版）** | **GroupNorm（8）** | **RandomCrop（84）** | **250（50,000）** | **約 25.7 秒** | **0.9623** | **85.0%** |

#### 主な技術的知見
1. **BatchNorm × EMA の統計量不整合（v1 のボトルネック）**：
   初期実装では再帰置換のバグにより ResNet18 に `BatchNorm2d` が残存していた。`BatchNorm` の `running_mean / running_var` は更新中のオンラインモデルの出力分布から算出されるため、重みを移動平均した EMA モデルでの推論時に分布ズレが発生し、ロス低下に対して成功率が 20.0% で頭打ちになった。全 20 層を `GroupNorm(8)` へ置換（検証スクリプトで `BN=0, GN=20` を確認）し、`RandomCrop(84)` と学習ステップ拡充を組み合わせた結果、平均最高スコアは +0.4367、成功率は +65.0 pt 改善した。
2. **データ読み込みボトルネックの解消**：
   `PyAV` による毎ステップの動画デコードが GPU 稼働率を圧迫していたため、起動時に全 25,650 フレームを `uint8` テンソルとして RAM キャッシュ（709.2 MB）する設計へ変更し、AMP（FP16）と組み合わせて 1 エポックの学習時間を約 5.4 倍短縮した。

---

## ディレクトリ構成

```text
mujoco-imitation-benchmark/
├── assets/                      # README 埋め込み用のロールアウト GIF
├── scripts/
│   ├── train.py                 # 学習スクリプト（AMP・EMA・定期保存対応）
│   └── eval.py                  # PushT シミュレータ評価・推論レイテンシ計測
├── src/
│   ├── data/
│   │   └── pusht_dataset.py     # RAM キャッシュ・Min-Max 正規化付き PushT データセット
│   └── models/
│       ├── vision_encoder.py    # ResNet18（GroupNorm）+ Crop + 状態特徴結合
│       ├── unet1d.py            # FiLM Conditioning 付き ConditionalUnet1D
│       └── diffusion_policy.py  # DDPM 学習ロス計算および DDIM 推論ループ
└── tests/
    └── test_diffusion_policy.py # 単体テスト（テンソル形状・順逆伝播・DDIM サンプリング）
```

---

## セットアップと実行方法

### 環境構築

```bash
uv sync
```

### 単体テストの実行

```bash
uv run python -m pytest -v tests/test_diffusion_policy.py
```

### 学習の実行（Google Colab T4 GPU 推奨）

```bash
python -m scripts.train \
  --epochs 250 \
  --batch-size 128 \
  --lr 1e-4 \
  --num-workers 2 \
  --save-every 25 \
  --save-dir checkpoints
```

### 評価・推論レイテンシ計測

```bash
SDL_VIDEODRIVER=dummy python -m scripts.eval \
  --checkpoint checkpoints/diffusion_policy_pusht_v2.pt \
  --num-episodes 20 \
  --num-inference-steps 10 \
  --video-path outputs/eval_v2_ddim_10.mp4
```
