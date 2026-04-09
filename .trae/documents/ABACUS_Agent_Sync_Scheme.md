# ABACUS智能体与ABACUS-Agent-Tools函数依赖同步方案

## 1. 方案概述

本方案旨在规范和管理 ABACUS 智能体工具集（位于 `toolbox/ABACUS/`）与上游依赖库 `abacus-agent-tools`（作为 submodule 安装在 `deps/abacus-agent-tools/`）之间的接口同步。

由于 `abacus-agent-tools` 处于持续迭代中，其核心函数的输入参数（Signature）和返回结构可能会发生变更。本方案通过引入自动化校验脚本和标准化的工作流，确保智能体工具能够及时感知上游变更，避免因依赖不一致导致的运行时错误。

## 2. 依赖架构

本项目采用如下依赖结构：

* **下游应用（消费者）**: `toolbox/ABACUS/abacus_*.py`

  * 这是智能体的具体工具实现文件（如 `abacus_scf.py`, `abacus_relax.py` 等）。

  * 它们通过 `import abacusagent...` 调用上游功能。

* **上游库（提供者）**: `toolbox/ABACUS/deps/abacus-agent-tools/`

  * 这是通过 `git submodule` 或 `pip` 方式引入的依赖库源码。

  * 核心逻辑位于 `src/abacusagent/` 目录下。

## 3. 自动化校验机制

为了替代人工检查，我们开发了专用的静态代码分析工具 `scripts/check_abacus_deps.py`。

### 3.1 工具核心原理

该脚本基于 Python 标准库 `ast` (Abstract Syntax Tree) 模块实现，无需实际运行庞大的计算任务即可完成检查：

1. **静态解析库文件**: 脚本会扫描 `deps/` 目录下的源码，提取所有函数的定义签名（参数列表、类型注解）。
    - **智能返回值推断**: 不仅识别 `return {...}` 字面量，还能追踪 `dict.update()` 调用和函数间的数据流（Fixpoint Iteration），从而自动推断出动态构建的返回值 Keys。
    - **特殊函数支持**: 内置了对 `collect_metrics` 等常用工具函数的参数解析逻辑，可根据调用参数动态推断返回 Key。
2. **静态解析工具文件**: 脚本会扫描当前目录下的 `abacus_*.py` 文件，识别出所有对 `abacusagent` 模块的函数调用。
3. **签名与用法校验**: 
    - **参数检查**: 校验传入的参数是否存在于库函数定义中（检测 `Unknown arguments`）。
    - **类型检查**: 对传入的字面量（Literal）参数进行类型一致性检查。
    - **返回值检查**: 跟踪函数调用结果变量的使用，校验访问的字典键（Keys）是否存在于库函数的返回值中。

### 3.2 使用方法

在 `toolbox/ABACUS/` 目录下执行以下命令：

```bash
python3 scripts/check_abacus_deps.py
```

### 3.3 输出解读

脚本会针对每个检测到的文件输出检查结果，关键状态如下：

* **\[OK]**: 验证通过。函数调用传入的参数与定义兼容。

* **\[WARNING]**: 潜在风险。
  - 通常表示存在库函数定义了必需参数（无默认值），但在调用时未显式通过关键字传入。
  - 或者是对返回值的键访问无法被静态推断（False Positive），需人工复核。

* **\[ERROR]**: 明确错误。
  - **Unknown arguments**: 调用了库函数中不存在的参数（通常发生在库函数删除了某个参数）。
  - **Argument Type Mismatch**: 传入的字面量类型与库函数注解不符（如应为 `int` 却传入 `str`）。
  - **Invalid Key Access**: 访问了库函数返回值中不存在的键。

  ```text
  [ERROR] Line 77: Unknown arguments for abacus_vibration_analysis: {'nfree'}
  [ERROR] Line 90: accessing key 'vib_entropy' from result of 'abacus_vibration_analysis', but it was not found in identified return keys: {'message'}
  ```

> **注意**：脚本对于外部依赖（如 `abacustest`）中的函数无法进行源码扫描，因此调用此类函数时只能检测到显式的异常返回（如 `{'message'}`），可能会误报其他 Key 缺失。遇到此类情况，请确认函数来源。

## 4. 依赖更新与同步工作流

当上游 `abacus-agent-tools` 发布新版本或您希望同步最新功能时，请严格按照以下步骤操作：

### 4.1 步骤一：拉取上游更新

根据 [ABACUS-agent-tools Git 同步指南](.trae/documents/ABACUS-agent-tools_Git同步指南.md)，我们需要保持 `sidereus-adam` 分支与官方 `upstream/develop` 分支的同步。

```bash
# 1. 进入 submodule 目录
cd deps/abacus-agent-tools

# 2. 确保在工作分支 sidereus-adam
git checkout sidereus-adam

# 3. 添加 upstream 远程仓库（仅首次需要）
# git remote add upstream https://github.com/deepmodeling/abacus-agent-tools.git

# 4. 获取上游最新更新
git fetch upstream

# 5. 合并上游开发分支
git merge upstream/develop
# 如遇冲突，请手动解决后提交

# 6. 推送更新到 origin
git push origin sidereus-adam

# 7. 返回项目根目录
cd ../..
```

**或者使用自动化脚本（推荐）：**

```bash
bash scripts/sync_abacus_agent_tools.sh
```

### 4.2 步骤二：执行依赖检查

代码更新后，立即运行校验脚本以检测是否存在 Breaking Changes：

```bash
python3 scripts/check_abacus_deps.py
```

### 4.3 步骤三：修复不兼容项

根据脚本输出的 `[ERROR]` 和 `[WARNING]` 信息，逐一修正 `abacus_*.py` 文件：

1. **定位变更**:

   * 查看报错信息中提及的函数名。

   * 查阅 `deps/abacus-agent-tools/src/` 下对应的源码，确认新版函数的参数列表。
2. **适配代码**:

   * **新增参数**: 如果上游增加了必需参数，需要在工具代码中补充传入（通常从 `kwargs['args']` 获取或设置默认值）。

   * **删除参数**: 移除工具代码中不再被支持的参数。

   * **重命名**: 更新参数键名以匹配新定义。
3. **验证修复**:

   * 每修改一个文件，建议重新运行一次脚本，直到所有红色的 `[ERROR]` 变为绿色的 `[OK]`。

### 4.4 步骤四：提交变更

确认所有检查通过后，提交工具代码的修改以及 submodule 的指针更新：

```bash
git add deps/abacus-agent-tools  # 记录 submodule 的新 commit id
git add abacus_*.py              # 记录工具代码的适配修改
git commit -m "chore: update abacus-agent-tools to latest and sync dependencies"
```

## 5. 最佳实践

1. **显式参数调用**: 在调用 `abacus-agent-tools` 函数时，**强烈建议使用关键字参数**（例如 `func(a=1, b=2)` 而非 `func(1, 2)`）。这不仅有助于静态分析工具更准确地工作，也能在参数顺序变更时提供更好的兼容性。
2. **依赖锁定**: 生产环境中应锁定 `abacus-agent-tools` 的具体 Commit ID 或版本号，避免意外引入不兼容的变更。
3. **定期巡检**: 即使不更新代码，也建议定期拉取上游最新代码进行一次兼容性扫描，提前发现潜在的 Breaking Changes。

