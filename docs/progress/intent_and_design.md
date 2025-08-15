### 実装意図（Intent）

現行の GRPOTrainer はサンプルあたり1枚の画像前提で、複数画像や動画（=複数フレーム）に未対応でした。本実装は、以下を目的とします。

- サンプル毎に複数画像/動画を扱える統一I/Oを導入
- Processor が message 型プロンプト（role/contentの会話メッセージ）入力にも対応
- 既存テキスト中心の報酬/損失は維持しつつ、Transformers / vLLM 双経路で multi-modal を安定化

受け入れ条件：`google/gemma-3-4b-it` × `Video-R1` / `Video-R1-datad` を用いた GRPO トレーニングが正常実行できること。

### 設計（Design Overview）

- Dataset（役割）
  - `prompt`: string または messages（role/content）。
  - `images`: List[Image]、`videos`: List[Frame] を保持可。単一 `image` は `images=[image]` に正規化。
  - 任意 `media_positions`（メディアトークン挿入位置）/`metadata`。

- Processor（役割）
  - 入力: `text=[...]` または `messages=[...]`、任意で `images=[[...]]`/`videos=[[...]]`。
  - 動画はフレームサンプリング後、各フレームを「視覚アイテム」として `images` と同列に統一。
  - 出力: `input_ids`/`attention_mask` と、視覚メタ `pixel_values`/`visual_item_lengths`/`visual_items_per_sample`、必要に応じて `image_grid_thw`/`pixel_attention_mask`/`image_sizes`。

- GRPOTrainer（役割）
  - messages 入力にも対応し、テンプレート適用後に生成を実行。
  - 可変長の視覚入力をメタに基づいてスライスして forward/損失へ受け渡し。
  - Transformers / vLLM 双方で multi-modal 入力を構築（モデル差異はキーで吸収）。
  - 報酬/損失はテキスト完了に対して現行どおり実施。

### 仕様・設定（per project_structure_specs）

- `specs/data/dataset_specs.yaml`: サンプルスキーマと例
- `specs/data/preprocessing_specs.yaml`: messages 対応 Processor I/O
- `specs/models/training_specs.yaml`: GRPO/visual/vLLM 設定
- `specs/schemas/*.json`: JSON Schema
- `configs/training/base_config.yaml`: 仕様参照

### 実装コンポーネント

- `src/specs/spec_manager.py`: 仕様ロード/バリデーション
- `src/data/video_r1_dataset.py`: Video-R1 系ローダ雛形（HF Hub 連携想定）
- `src/processing/multimodal_processor.py`: messages 対応のマルチモーダル Processor アダプタ
- `src/training/grpo_multimodal_trainer.py`: 複数画像/動画・messages対応の GRPO 拡張
- `src/cli/train_grpo_video.py`: CLI エントリ（配線雛形）

### 受け入れ戦略

1) HF Hub 上の `Video-R1`/`Video-R1-datad` の実スキーマに合わせてローダを確定
2) 小規模サブセットで generate→損失計算→ログのスモーク
3) 本番設定へ段階的に拡大（vLLM/server or colocate を選択）


