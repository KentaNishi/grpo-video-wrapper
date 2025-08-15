### 進捗（Progress）

- 仕様/設定
  - 作成: `specs/data/dataset_specs.yaml`, `specs/data/preprocessing_specs.yaml`, `specs/models/training_specs.yaml`
  - JSON Schema: `specs/schemas/data_schema.json`, `specs/schemas/models_schema.json`
  - Hydra参照雛形: `configs/training/base_config.yaml`
- 実装
  - 仕様ローダ: `src/specs/spec_manager.py`
  - データセット: `src/data/video_r1_dataset.py`（HF Hub 読込の雛形／正規化関数を実装）
  - Processor: `src/processing/multimodal_processor.py`（messages 対応、統一I/O）
  - Trainer: `src/training/grpo_multimodal_trainer.py`（複数画像/動画・messages対応、標準generate経路）
  - CLI: `src/cli/train_grpo_video.py`（配線雛形、実データ接続前は NotImplemented）
- テスト
  - 単体: `tests/unit/test_processor_messages.py`（messages入力の受理を確認）
  - 結合: `tests/integration/test_trainer_multimodal_textonly_fallback.py`（DLを伴うため環境変数でopt-in）
  - 受け入れ: `tests/acceptance/test_acceptance_video_r1_gemma3.py`（現状はNotImplemented到達をスモーク）

### 残作業（TODOs）

- データセット接続
  - HF Hub 上の `Video-R1` / `Video-R1-datad` の正確なリポジトリ名・列スキーマの確認
  - 正式名 `Video-R1/Video-R1-data` を既定に反映済み。列（problem/options/path/solution等）の型差異があれば実装を追随
  - `src/data/video_r1_dataset.py` の `load_video_r1_dataset()` 実装を確定（ストリーミング/ローカルキャッシュ、認証）
  - 動画フレームのサンプリング戦略（`max_video_frames`, `video_frame_strategy`）の実装
- Processor 詳細
  - 対象モデル（Gemma-3）のチャットテンプレート適用とメディアトークンの正確な挿入（prefix/inlineの切替）
  - 複数画像/フレームの `pixel_values`/`visual_item_lengths`/`visual_items_per_sample` 出力の整合性確認（list-of-list対応）
  - 今回、`processing_class` は `MessagesCapableMultiModalProcessor` アダプタで統一呼出（CLI/Trainer側に配線済）
- Trainer/vLLM
  - vLLM server/colocate の実行モード選択と引数化（TP, gpu_memory_utilization, guided decodingなど）
  - multi_modal_data キーマッピング（`image_key`/`video_key`）の確認（Gemma-3用）
  - メモリ/速度計測とパラメータ（TP/キャッシュ）調整（H100向け）
- 報酬/ロギング
  - 実際の報酬関数（Video-R1に応じた自動採点 or heursitic）を配線
  - ログ整備（画像/動画の代表サンプルの可視化、W&B連携）
- 設定/検証
  - Hydra設定の拡充（実験別設定、リソース別設定）
  - JSON Schemaの詳細化（messages 構造、画像/フレーム型の厳密記述）
- テスト
  - 実データでの結合/受け入れテスト（GPU環境での実行）
  - エッジケース（0画像、長尺動画、巨大解像度）のテスト追加

### 追加の具体タスク

- CLI: vLLMモード（server/colocate）の切替引数、`--vllm-tp`, `--vllm-gpu-mem`, `--vllm-host`, `--vllm-port` などを追加
- Trainer: vLLM引数の受け渡し（GRPOConfigの該当フィールド）とmulti-modal入力の整合
- Dataset: 大規模動画のプリキャッシュ/プリデコードオプション、エラー/欠損パスのスキップ処理
- Processor: 動画→代表N枚抽出のポリシー化（上限/戦略をspec/configから適用）
- Docs: GPUクラウド実行の推奨設定（H100, CUDA 12.8, flash-attn wheel使用）

### 次アクション（Next Steps）

1) HF Hub の Video-R1 スキーマ確定 → ローダ実装確定（frames抽出/正規化）
2) CLI から学習が通るまで配線（小規模バッチでスモーク）
3) GPU環境で GRPO の短時間ジョブを実行し、受け入れ基準を満たすことを確認
4) vLLM 経路の最適化とログ/モニタリング整備


