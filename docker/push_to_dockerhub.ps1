# GRPO Video Docker Image Build and Push Script for Windows PowerShell
param(
    [string]$DockerHubUsername = "YOUR_USERNAME_HERE",
    [string]$ImageName = "grpo-video-h100",
    [string]$Tag = "latest"
)

$FullImageName = "$DockerHubUsername/$ImageName`:$Tag"

Write-Host "=== GRPO Video Docker Image Build and Push Script ===" -ForegroundColor Cyan
Write-Host "DockerHub Username: $DockerHubUsername" -ForegroundColor Yellow
Write-Host "Image Name: $ImageName" -ForegroundColor Yellow
Write-Host "Tag: $Tag" -ForegroundColor Yellow
Write-Host "Full Image Name: $FullImageName" -ForegroundColor Yellow
Write-Host ""

# 1. イメージのビルド
Write-Host "Step 1: Building Docker image..." -ForegroundColor Green
docker build -f Dockerfile -t "$ImageName`:$Tag" .
if ($LASTEXITCODE -ne 0) {
    Write-Host "❌ Image build failed!" -ForegroundColor Red
    exit 1
}
Write-Host "✓ Image built successfully" -ForegroundColor Green

# 2. イメージのリネーム
Write-Host "Step 2: Tagging image for DockerHub..." -ForegroundColor Green
docker tag "$ImageName`:$Tag" $FullImageName
if ($LASTEXITCODE -ne 0) {
    Write-Host "❌ Image tagging failed!" -ForegroundColor Red
    exit 1
}
Write-Host "✓ Image tagged as $FullImageName" -ForegroundColor Green

# 3. DockerHubへのログイン確認
Write-Host "Step 3: Checking Docker login status..." -ForegroundColor Green
$dockerInfo = docker info 2>&1
if ($dockerInfo -match "Username") {
    Write-Host "✓ Logged in to DockerHub" -ForegroundColor Green
} else {
    Write-Host "⚠️  Not logged in to DockerHub. Please run 'docker login' first." -ForegroundColor Yellow
    Write-Host "   Then run this script again." -ForegroundColor Yellow
    exit 1
}

# 4. イメージのプッシュ
Write-Host "Step 4: Pushing image to DockerHub..." -ForegroundColor Green
docker push $FullImageName
if ($LASTEXITCODE -ne 0) {
    Write-Host "❌ Image push failed!" -ForegroundColor Red
    exit 1
}
Write-Host "✓ Image pushed successfully to DockerHub" -ForegroundColor Green

Write-Host ""
Write-Host "🎉 Success! Your image is now available at:" -ForegroundColor Cyan
Write-Host "   docker pull $FullImageName" -ForegroundColor White
Write-Host ""
Write-Host "To use this image:" -ForegroundColor Cyan
Write-Host "   docker run --rm -it --gpus all $FullImageName bash" -ForegroundColor White
