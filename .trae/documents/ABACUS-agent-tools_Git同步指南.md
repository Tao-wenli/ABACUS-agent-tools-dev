# ABACUS-agent-tools Git 同步指南

## 概述

本文档详细说明了 ABACUS 智能体项目中 `abacus-agent-tools` 子模块的 Git 同步需求、配置方法和操作流程，供开发团队参考使用。

## 项目结构与同步需求

### 仓库关系

- **Upstream 仓库**：`https://github.com/deepmodeling/abacus-agent-tools.git`
  - 官方主仓库，包含最新的功能更新和 bug 修复
  - 主要分支：`main`（稳定版本）、`develop`（开发版本）

- **Origin 仓库**：`https://github.com/QuantumMisaka/abacus-agent-tools`
  - Fork 仓库，用于 Sidereus-Adam 项目的定制开发
  - 主要分支：`sidereus-adam`（项目专用分支）

### 同步策略

**核心原则**：保持 `sidereus-adam` 分支与 `upstream/develop` 分支同步，确保获得最新功能的同时维护项目特定的修改。该子模块在本项目中的实际路径为 `adam-tools/toolbox/ABACUS/deps/abacus-agent-tools`，作为父仓库的 Git 子模块存在。

**父仓库常用子模块命令**：
- `git submodule update --init --recursive`
- `git submodule update --remote --recursive`
- `git submodule foreach 'git fetch --all'`

## Git 配置

### 远程仓库配置

```bash
# 查看当前远程仓库配置
git remote -v

# 预期输出：
# origin    https://github.com/QuantumMisaka/abacus-agent-tools (fetch)
# origin    https://github.com/QuantumMisaka/abacus-agent-tools (push)
# upstream  https://github.com/deepmodeling/abacus-agent-tools.git (fetch)
# upstream  https://github.com/deepmodeling/abacus-agent-tools.git (push)
```

### 分支结构

```bash
# 查看所有分支
git branch -a

# 预期分支结构：
# * sidereus-adam                    # 当前工作分支
#   main                             # 本地主分支
#   remotes/origin/develop           # Origin 的开发分支
#   remotes/origin/main              # Origin 的主分支
#   remotes/origin/sidereus-adam     # Origin 的项目分支
#   remotes/upstream/develop         # Upstream 的开发分支
#   remotes/upstream/main            # Upstream 的主分支
```

## 同步操作流程

### 1. 初始配置（仅首次执行）

```bash
# 进入 abacus-agent-tools 目录
cd /path/to/abacus-agent-tools

# 添加 upstream 远程仓库（如果尚未配置）
git remote add upstream https://github.com/deepmodeling/abacus-agent-tools.git

# 验证远程仓库配置
git remote -v
```

### 2. 日常同步流程

#### 步骤 1：检查当前状态

```bash
# 确保在 sidereus-adam 分支
git checkout sidereus-adam

# 检查工作区状态
git status
```

#### 步骤 2：获取最新更新

```bash
# 从 upstream 获取最新分支信息
git fetch upstream

# 可选：查看即将同步的更新
git log --oneline sidereus-adam..upstream/develop
```

#### 步骤 3：执行同步

```bash
# 将 upstream/develop 的更新合并到当前分支
git merge upstream/develop

# 如果出现冲突，需要手动解决后提交
# git add .
# git commit -m "Resolve merge conflicts"
```

#### 步骤 4：推送更新

```bash
# 将同步后的分支推送到 origin
git push origin sidereus-adam
```

#### 步骤 5：验证同步结果

```bash
# 检查最终状态
git status
git log --oneline -5
```

### 2.1 预检与合并后验证清单
- 预检：工作区干净、重要本地更改已提交、查看 `sidereus-adam..upstream/develop` 差异日志、备份关键修改。
- 合并后：运行项目 smoke test（SCF/L1/L0 路径）、检查 ABI/API 变化、如子模块函数签名变化，及时修订父仓库调用代码并记录。

### 3. 完整同步脚本

为便于操作，可以使用以下脚本进行自动化同步：

```bash
#!/bin/bash
# sync_abacus_agent_tools.sh

set -e  # 遇到错误时退出

echo "开始同步 abacus-agent-tools..."

# 检查当前目录
if [[ ! -d ".git" ]]; then
    echo "错误：当前目录不是 Git 仓库"
    exit 1
fi

# 切换到 sidereus-adam 分支
echo "切换到 sidereus-adam 分支..."
git checkout sidereus-adam

# 检查工作区状态
if [[ -n $(git status --porcelain) ]]; then
    echo "警告：工作区有未提交的更改，请先处理"
    git status
    exit 1
fi

# 获取 upstream 更新
echo "获取 upstream 更新..."
git fetch upstream

# 显示即将同步的更新
echo "即将同步的更新："
git log --oneline sidereus-adam..upstream/develop

# 执行合并
echo "执行合并..."
git merge upstream/develop

# 推送到 origin
echo "推送到 origin..."
git push origin sidereus-adam

echo "同步完成！"
git status
```

### 3.1 项目内置脚本与使用

脚本路径：`scripts/sync_abacus_agent_tools.sh`

工作流步骤：
- 初始化并更新子模块（如果父目录是 Git 仓库）
- 进入子模块目录
- **自动检查并添加 `upstream` 远程仓库**
- 切换到 `sidereus-adam`
- 获取 `upstream/develop` 最新更新
- 查看差异并执行合并
- 推送到 `origin/sidereus-adam`
- 打印最终状态与最近提交

脚本内容：

```bash
#!/usr/bin/env bash
set -e

SUBMODULE_PATH="deps/abacus-agent-tools"
if [ ! -d "$SUBMODULE_PATH" ]; then
  SUBMODULE_PATH="adam-tools/toolbox/ABACUS/deps/abacus-agent-tools"
fi

echo "初始化子模块"
if [ -d ".git" ] || git rev-parse --git-dir > /dev/null 2>&1; then
    git submodule update --init --recursive || echo "警告：子模块更新失败，尝试继续..."
else
    echo "当前目录不是 Git 仓库，跳过子模块初始化"
fi

echo "进入子模块目录：$SUBMODULE_PATH"
cd "$SUBMODULE_PATH"

echo "远程仓库配置"
if ! git remote | grep -q "^upstream$"; then
    echo "自动添加 upstream 远程仓库..."
    git remote add upstream https://github.com/deepmodeling/abacus-agent-tools.git
fi
git remote -v

echo "切换到工作分支 sidereus-adam"
git checkout sidereus-adam

echo "检查工作区状态"
if [ -n "$(git status --porcelain)" ]; then
  echo "工作区存在未提交更改"; exit 1
fi

echo "获取上游 upstream/develop 更新"
git fetch upstream

echo "查看即将合并的差异"
git log --oneline sidereus-adam..upstream/develop || true

echo "合并 upstream/develop 到 sidereus-adam"
git merge upstream/develop || true

echo "推送到 origin/sidereus-adam"
git push origin sidereus-adam

echo "最终状态与最近提交"
git status
git log --oneline -5
```

执行命令：

```bash
bash scripts/sync_abacus_agent_tools.sh
```

## 常见问题与解决方案

### 1. 合并冲突处理

当出现合并冲突时：

```bash
# 查看冲突文件
git status

# 手动编辑冲突文件，解决冲突标记
# <<<<<<< HEAD
# 当前分支的内容
# =======
# upstream/develop 的内容
# >>>>>>> upstream/develop

# 标记冲突已解决
git add <冲突文件>

# 完成合并
git commit -m "Resolve merge conflicts with upstream/develop"
```

### 2. 分支状态异常

如果发现分支状态异常（如 detached HEAD）：

```bash
# 创建并切换到新的 sidereus-adam 分支
git checkout -b sidereus-adam-new

# 推送新分支
git push origin sidereus-adam-new

# 删除旧分支（谨慎操作）
git push origin --delete sidereus-adam
git branch -D sidereus-adam

# 重命名新分支
git branch -m sidereus-adam-new sidereus-adam
```

### 3. 远程仓库配置错误

重新配置远程仓库：

```bash
# 删除错误的远程仓库
git remote remove upstream

# 重新添加正确的远程仓库
git remote add upstream https://github.com/deepmodeling/abacus-agent-tools.git

# 验证配置
git remote -v
```

### 4. 子模块场景下的远程修复
```bash
cd adam-tools/toolbox/ABACUS/abacus-agent-tools
git remote set-url origin https://github.com/QuantumMisaka/abacus-agent-tools
git remote set-url upstream https://github.com/deepmodeling/abacus-agent-tools.git
git fetch --all
```

## 同步频率建议

- **日常开发**：每周同步一次，确保获得最新功能和修复
- **重要更新**：当 upstream/develop 有重大更新时及时同步
- **发布前**：在项目发布前必须同步最新版本

## 注意事项

1. **备份重要更改**：同步前确保重要的本地更改已提交
2. **测试验证**：同步后应进行基本功能测试
3. **文档更新**：如有 API 变更，需同步更新相关文档
4. **依赖检查**：注意检查是否有新的依赖项需要安装
5. **uv.lock 提示**：子模块包含 `uv.lock`，同步后如依赖有变化需重新安装环境（参考 `environment.yml`）。

## 相关文件

- 项目配置：`config/configure.json`
- 环境配置：`abacus-agent-tools/environment.yml`
- 依赖管理：`abacus-agent-tools/pyproject.toml`

---

**文档版本**：1.1  
**最后更新**：2025年11月  
**维护者**：Sidereus Team
