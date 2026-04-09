#!/usr/bin/env bash
set -e

# update abacustest to newest version
pip install --upgrade abacustest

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