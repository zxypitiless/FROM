# Git推送修复脚本
# 从Git中移除大文件，然后重新推送

Write-Host "=========================================="
Write-Host "Git推送修复脚本"
Write-Host "=========================================="

# 1. 检查pytorch目录是否被Git跟踪
Write-Host "`n[1/5] 检查pytorch目录状态..."
$pytorchTracked = git ls-files pytorch/ 2>$null
if ($pytorchTracked) {
    Write-Host "⚠️  发现pytorch目录已被Git跟踪，需要移除"
    Write-Host "从Git索引中移除pytorch目录（保留本地文件）..."
    git rm -r --cached pytorch/
    if ($LASTEXITCODE -eq 0) {
        Write-Host "✅ pytorch目录已从Git索引中移除"
    }
} else {
    Write-Host "✅ pytorch目录未被Git跟踪"
}

# 2. 检查其他大文件
Write-Host "`n[2/5] 检查其他可能的大文件..."
$largeFiles = git ls-files | ForEach-Object {
    $file = $_
    if (Test-Path $file) {
        $size = (Get-Item $file).Length
        if ($size -gt 50MB) {
            [PSCustomObject]@{
                File = $file
                SizeMB = [math]::Round($size/1MB, 2)
            }
        }
    }
} | Where-Object { $null -ne $_ }

if ($largeFiles) {
    Write-Host "⚠️  发现以下大文件："
    $largeFiles | Format-Table -AutoSize
    Write-Host "建议：确保这些文件在.gitignore中"
} else {
    Write-Host "✅ 未发现异常大的文件"
}

# 3. 检查.gitignore
Write-Host "`n[3/5] 检查.gitignore配置..."
$gitignoreContent = Get-Content .gitignore -Raw
if ($gitignoreContent -match "pytorch/") {
    Write-Host "✅ .gitignore已包含pytorch/"
} else {
    Write-Host "⚠️  .gitignore未包含pytorch/，正在添加..."
    Add-Content .gitignore "`npytorch/"
}

# 4. 提交更改
Write-Host "`n[4/5] 提交更改..."
git add .gitignore
if ($pytorchTracked) {
    git add -A
}
git commit -m "Remove large files from Git tracking"
if ($LASTEXITCODE -eq 0) {
    Write-Host "✅ 更改已提交"
} else {
    Write-Host "⚠️  没有需要提交的更改"
}

# 5. 尝试推送
Write-Host "`n[5/5] 尝试推送到远程仓库..."
Write-Host "注意：如果推送仍然失败，可能需要："
Write-Host "  - 使用Git LFS管理大文件"
Write-Host "  - 或者从Git历史中完全移除大文件（使用git filter-branch或BFG）"
Write-Host ""
$push = Read-Host "是否现在尝试推送？(Y/N)"
if ($push -eq "Y" -or $push -eq "y") {
    git push -u origin main
}

Write-Host "`n=========================================="
Write-Host "脚本执行完成"
Write-Host "=========================================="

