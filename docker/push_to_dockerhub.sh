#!/usr/bin/env bash
set -euo pipefail

# 設定
DOCKERHUB_USERNAME=${DOCKERHUB_USERNAME:-"hbengineer"}
IMAGE_NAME="grpo-video-h100"
TAG=${TAG:-"latest"}
FULL_IMAGE_NAME="${DOCKERHUB_USERNAME}/${IMAGE_NAME}:${TAG}"

echo "=== GRPO Video Docker Image Build and Push Script ==="
echo "DockerHub Username: ${DOCKERHUB_USERNAME}"
echo "Image Name: ${IMAGE_NAME}"
echo "Tag: ${TAG}"
echo "Full Image Name: ${FULL_IMAGE_NAME}"
echo ""

# 1. イメージのビルド
echo "Step 1: Building Docker image..."
docker build -f Dockerfile -t ${IMAGE_NAME}:${TAG} .
echo "✓ Image built successfully"

# 2. イメージのリネーム
echo "Step 2: Tagging image for DockerHub..."
docker tag ${IMAGE_NAME}:${TAG} ${FULL_IMAGE_NAME}
echo "✓ Image tagged as ${FULL_IMAGE_NAME}"

# 3. DockerHubへのログイン確認
echo "Step 3: Checking Docker login status..."
if ! docker info | grep -q "Username"; then
    echo "⚠️  Not logged in to DockerHub. Please run 'docker login' first."
    echo "   Then run this script again."
    exit 1
fi
echo "✓ Logged in to DockerHub"

# 4. イメージのプッシュ
echo "Step 4: Pushing image to DockerHub..."
docker push ${FULL_IMAGE_NAME}
echo "✓ Image pushed successfully to DockerHub"

echo ""
echo "🎉 Success! Your image is now available at:"
echo "   docker pull ${FULL_IMAGE_NAME}"
echo ""
echo "To use this image:"
echo "   docker run --rm -it --gpus all ${FULL_IMAGE_NAME} bash"
