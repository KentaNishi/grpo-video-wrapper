## Video Language Model Post-Training ガイド

本ガイドは、Video Language Model (Video LLM) のPost Training工程（前処理→SFT→選好/報酬→整合→圧縮→評価/配備）を俯瞰し、各ステップ間の受け渡し仕様（インターフェース）を統一するための実務的リファレンスです。

### 目的と範囲
- **目的**: 各工程の疎結合化、再現性、交換可能性を高める共通データ契約の提示
- **対象**: SFT、DPO/ORPO、RM/PPO、セーフティ、量子化/蒸留、評価/配備

### 全体フロー（概念）
- **データ準備**: 生動画・メタデータ収集、アノテーション（キャプション/QA/時系列グラウンディング/会話）、データ監査
- **前処理・キャッシュ**: クリッピング、フレームサンプリング、リサイズ/正規化、音声特徴抽出、特徴キャッシュ
- **SFT**: インストラクション/会話データの教師あり学習（target-only loss）
- **Preference/Reward**: DPO/ORPO向け選好ペア、またはReward Model用スコアデータ
- **RL/Alignment（任意）**: RM+PPO等で方策最適化、またはオフライン整合（DPO/ORPO）
- **圧縮・最適化**: LoRAマージ、蒸留、量子化（AWQ/GPTQ/INT8/FP8）
- **評価・配備**: ベンチマーク/人手評価、サービング、監視/ログ

---

## インターフェース定義（JSONL想定）

### 生アセット（カタログ）
```json
{"id":"vid_123","uri":"s3://bucket/path.mp4","fps":30,"duration_s":12.3,"resolution":[1280,720],"has_audio":true,"licenses":["CC-BY-4.0"],"split":"train"}
```

### アノテーション（単発/会話）
```json
{"asset_id":"vid_123","segment":{"start_s":2.0,"end_s":9.5},"task":"caption|qa|tg|ocr|asr","prompt":"質問または指示","response":"正解テキスト","meta":{"language":"ja","source":"crowd"}}
```
```json
{"asset_id":"vid_123","segment":{"start_s":0.0,"end_s":15.0},"conversation":[{"role":"user","content":"動画について教えて","time_s":0.0},{"role":"assistant","content":"..."},{"role":"user","content":"..."}],"safety_tags":["safe"]}
```

### 前処理キャッシュ
```json
{"asset_id":"vid_123","segment":{"start_s":2.0,"end_s":9.5},"frames_path":"cache/vid_123_2.0_9.5.npy","frame_stride":2,"num_frames":64,"vision_norm":{"mean":[0.48,0.46,0.40],"std":[0.23,0.22,0.22]},"audio_feat_path":"cache/vid_123_2.0_9.5.mfcc.npy","sr":16000,"sample_seed":42}
```

### SFTサンプル
```json
{"id":"sft_0001","modalities":{"video":{"frames_path":"cache/vid_123_2.0_9.5.npy","num_frames":64,"fps":15},"audio":{"feat_path":"cache/vid_123_2.0_9.5.mfcc.npy","sr":16000}},"system":"You are a helpful video assistant.","prompt":"指示/質問","target":"望ましい回答","loss_mask":"target_only","max_context_frames":64}
```

### 選好ペア（DPO/ORPO）
```json
{"id":"pref_0001","modalities":{"video":{"frames_path":"...","num_frames":64}},"prompt":"同一プロンプト","response_a":"出力A","response_b":"出力B","preferred":"a","rater":"crowd|auto","reason":"Aは時間位置を正確に参照"}
```

### Reward Model教師データ
```json
{"id":"rm_0001","modalities":{"video":{"frames_path":"..."}},"prompt":"...","response":"生成テキスト","score":0.71,"aspects":{"helpfulness":0.8,"correctness":0.7,"safety":0.9}}
```

### RLロールアウト（PPO等）
```json
{"id":"rl_0001","prompt":"...","modalities":{"video":{"frames_path":"..."}},"gen":{"text":"応答","tokens":[123,45],"logprobs":[-0.1,-0.2]},"value_estimates":[0.2,0.1],"advantages":[0.3,0.0]}
```

### セーフティ審査
```json
{"id":"sfty_0001","prompt":"...","response":"...","video_meta":{"duration_s":12.3},"violations":["none"],"blocked":false,"notes":""}
```

### 評価 I/O
```json
{"id":"eval_0001","benchmark":"MVBench","task":"ActionOrdering","modalities":{"video":{"frames_path":"..."}},"prompt":"...","gold":"..."}
```
```json
{"id":"eval_0001","prediction":"モデル出力","metrics":{"exact_match":1.0,"bleu":0.42,"temporal_acc":0.8}}
```

### モデル推論API
- 入力
```json
{"api":"generate","inputs":{"system":"...","prompt":"...","modalities":{"video":{"frames_path":"...","num_frames":64},"audio":{"feat_path":"...","sr":16000}}},"decoding":{"max_new_tokens":256,"temperature":0.7,"top_p":0.9,"stop":["</s>"]}}
```
- 出力
```json
{"text":"応答","tokens":[1,2],"scores":{"avg_logprob":-0.15,"toxicity":0.01},"safety":{"blocked":false,"reasons":[]},"timing":{"prefill_ms":35,"decode_ms":120}}
```

---

## バッチ/テンソル規約（最小限）
- **動画**: float32 正規化済、形状 `[B, T, H, W, C]` またはパッチ埋め込み `[B, T, N_patches, D]`
- **音声**: `[B, L, F]`（例: Log-Mel）
- **マスク**: `attention_mask_video`（時系列長T）、`attention_mask_text`
- **タイムスタンプ整合**: クリップ境界と会話`time_s`のズレは1フレーム以内

## ディレクトリ規約（例）
- `data/raw/{split}/videos/*`
- `data/annotations/{split}.jsonl`
- `data/cache/{frames,audio}/*`
- `data/train/{sft.jsonl,prefs.jsonl,rm.jsonl}`
- `data/eval/{mvbench.jsonl,...}`

## ステップ間の契約（Expectations）
- **前処理→学習**: 参照は絶対/URIで一意、欠損なし、`num_frames`/`frame_stride`明記
- **SFT→Preference/RM**: 同一`prompt`+モダリティ参照で比較可能、重複排除キーで再出現防止
- **Preference/RM→RL**: テキスト以外にログ確率・長さ正規化仕様を固定
- **学習→セーフティ**: `blocked=true`は学習除外/重み低下の方針を文書化
- **学習→評価**: 乱数種、デコーダ設定、チェックポイントIDを完全ログ

## よくある設計選択
- **オフライン整合**: DPO/ORPO（高速・安定、RM/RL不要）
- **オンライン整合**: RM+PPO（高コストだが柔軟）
- **圧縮**: LoRA→マージ→AWQ/GPTQ（サービング効率重視）

## 実務チェックリスト（抜粋）
- **データ監査**: ライセンス/PII/有害性フィルタ済
- **前処理**: `frames_path`/`num_frames`/`frame_stride`の完全性
- **学習**: ログ（乱数種/学習率/スケジュール/デコーダ設定）
- **セーフティ**: スコア閾値・ブロック方針/逸脱ハンドリング
- **評価**: ベンチ選定、指標定義、人手評価との整合
- **配備**: 量子化/蒸留の影響評価、監視メトリクス定義

---

### まとめ
- Video LLMのPost Trainingは「前処理→SFT→選好/報酬→整合（DPO/ORPO or RL）→セーフティ→圧縮→評価/配備」。
- 本ガイドのJSONL/パス規約を満たせば各工程は疎結合で交換可能。
- `frames_path`/`num_frames`/`segment`と`prompt`/`response`をコアとした共通契約で、選好・RM・RL・評価を横断的に接続。
