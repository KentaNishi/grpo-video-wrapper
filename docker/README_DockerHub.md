# DockerHubへのイメージプッシュ方法

このディレクトリには、GRPO Video Dockerイメージをビルドして個人のDockerHubにプッシュするためのスクリプトが含まれています。

## 前提条件

1. Dockerがインストールされていること
2. DockerHubアカウントを持っていること
3. DockerHubにログインしていること

## 使用方法

### 1. DockerHubへのログイン

```bash
docker login
# ユーザー名とパスワード（またはアクセストークン）を入力
```

### 2. スクリプトの実行

#### Linux/macOS (bash)
```bash
# ユーザー名を設定して実行
DOCKERHUB_USERNAME=your_username ./push_to_dockerhub.sh

# または、スクリプト内のユーザー名を編集して実行
./push_to_dockerhub.sh
```

#### Windows (PowerShell)
```powershell
# ユーザー名を指定して実行
.\push_to_dockerhub.ps1 -DockerHubUsername "your_username"

# または、スクリプト内のユーザー名を編集して実行
.\push_to_dockerhub.ps1
```

### 3. 手動での実行

スクリプトを使用しない場合は、以下のコマンドを順番に実行してください：

```bash
# 1. イメージのビルド
docker build -f Dockerfile -t grpo-video-h100:latest .

# 2. イメージのリネーム（タグ付け）
docker tag grpo-video-h100:latest your_username/grpo-video-h100:latest

# 3. DockerHubへのプッシュ
docker push your_username/grpo-video-h100:latest
```

## カスタマイズ

### タグの変更
```bash
# 特定のタグを指定
TAG=v1.0.0 ./push_to_dockerhub.sh

# PowerShell
.\push_to_dockerhub.ps1 -Tag "v1.0.0"
```

### イメージ名の変更
```bash
# カスタムイメージ名
IMAGE_NAME=my-custom-name ./push_to_dockerhub.sh

# PowerShell
.\push_to_dockerhub.ps1 -ImageName "my-custom-name"
```

## プッシュ後の使用方法

プッシュが完了すると、他の環境で以下のコマンドでイメージを取得できます：

```bash
docker pull your_username/grpo-video-h100:latest
```

## トラブルシューティング

### ログインエラー
```bash
# ログイン状態の確認
docker info

# 再ログイン
docker logout
docker login
```

### プッシュエラー
- DockerHubのストレージ制限を確認
- イメージサイズが大きすぎないか確認
- ネットワーク接続を確認

### 権限エラー
- DockerHubアカウントの権限を確認
- リポジトリが存在するか確認

## 注意事項

- 初回プッシュ時は時間がかかる場合があります
- イメージサイズが大きいため、安定したネットワーク接続が必要です
- プッシュ前にローカルでイメージが正常に動作することを確認してください
