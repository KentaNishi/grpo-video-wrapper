### H100 GPU クラウド実行用 Docker 手順

1) イメージのビルドと起動（プロジェクト直下のDockerfileとpyproject.toml、flash-attnの.whlを利用）
```
chmod +x docker/build_and_run.sh
./docker/build_and_run.sh
```

2) 事前ダウンロード（GPU時間節約のためHF CLIでモデル/データをキャッシュ）
```
chmod +x docker/prepull_hf_assets.sh
HF_TOKEN=xxxxxxxx \
bash docker/prepull_hf_assets.sh \
  --models google/gemma-3-4b-it \
  --datasets Video-R1 Video-R1-datad \
  --cache /opt/hf
```

3) コンテナ内で学習を起動（データローダ接続後）
```
python -m src.cli.train_grpo_video \
  --model google/gemma-3-4b-it \
  --output_dir outputs/grpo_multimodal
```

メモ
- 直下のDockerfileで公式推奨のuv/condaのどちらかに統一し、pyproject.tomlから依存を解決します
- flash-attnはローカルの.whlをCOPYしてインストールするため、ビルドにCUDAツールチェインは不要です
- 主要依存: TRL 0.21.0, Transformers 4.55.0, vLLM >= 0.10.0, Accelerate 1.10.0
- 追加: decord / OpenCV（動画フレーム抽出）


