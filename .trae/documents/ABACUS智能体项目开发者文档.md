# ABACUS智能体项目开发者文档

状态核验与修订摘要（2026-01-16 v2）
- **版本信息**：`version=1.1.10`、后端 `abacus-agent-tools=0.2.5`、容器 `abacus:1.0.5`。
- **架构升级**：
  - 完善了从0D到3D的全维度结构建模能力，新增1D结构（纳米管/聚合物）构建工具。
  - **重构原子选择机制**：引入基于文件的原子选择接口 (`stru_basic_selector`)，统一采用 1-based 索引规范，消除大模型长上下文遗忘风险。
- **功能增强**：
  - 新增电子结构分析工具：`abacus_worker_elf` (ELF), `abacus_worker_spin_density` (自旋密度), `abacus_worker_charge_diff` (电荷密度差)。
  - 新增MD分析工具：`abacus_basic_rdf_calculator` (径向分布函数)。
  - 完善基础结构工具：`stru_basic_info`, `stru_basic_detail`。
  - 完善输入修改工具：`abacus_basic_inputs_modifier`, `abacus_basic_stru_modifier`, `abacus_basic_kpt_generator`。
- **文档更新**：全面更新工具列表，修正工具层级分类，补充新工具说明；系统性扩充原子选择规范与1-based索引原则。

## 1. 项目概述与架构

### 1.1 项目基本信息

* **项目名称**: ABACUS (原子算筹) 的 ADAM 智能体
* **版本**: 1.1.10
* **定位**: 基于ATP协议的ABACUS第一性原理计算智能体工具集
* **核心价值**: 通过ATP协议框架连接AI大语言模型与ABACUS计算任务
* **技术标识**:
  * 容器版本: `abacus:1.0.5`
  * 后端版本: `0.2.5`
  * Python要求: `3.11 - 3.12`

### 1.2 项目使命

ABACUS智能体项目基于Adam Tool Protocol (ATP)协议框架，通过三层工具架构设计，让用户能够通过自然语言与ABACUS第一性原理计算软件进行交互，降低材料电子结构计算的技术门槛，提升科研效率。

### 1.3 核心设计理念

项目遵循 "The Zen of Python" 哲学，强调明确性、简洁性和可读性。

#### 1.3.1 ATP协议工具框架
* **工具标准化**: 基于ATP协议的统一工具接口 (`adam_community.tool.Tool`)
* **分层抽象**: L2 (专用) > L1 (通用) > L0 (基础) 的优先级调度机制
* **依赖解耦**: 通过函数调用方式使用 `abacus-agent-tools`，保持架构独立

#### 1.3.2 三层工具架构原则
* **L2层**: 高度专业化，面向特定ABACUS计算任务或复杂结构建模任务，内置最佳实践。
* **L1层**: 通用性强，可复用的ABACUS操作组件及基础结构构建工具。
* **L0层**: 基础设施，系统级服务和文件操作。

### 1.4 整体架构图

```mermaid
graph TD
    A[用户自然语言输入] --> B[AI大语言模型]
    B --> C[ATP协议工具调度]
    C --> D[三层工具架构]
    
    subgraph "ABACUS智能体项目 (ATP协议)"
        D --> E[L2: 任务专用工具]
        D --> F[L1: 通用工具]
        D --> G[L0: 基础工具]
        
        E -.-> |结构建模| E1[stru_worker_*]
        E -.-> |计算任务| E2[abacus_worker_*]
    end
    
    subgraph "依赖支持"
        E --> H[ABACUS-Agent-Tools]
        F --> H
        H --> I[ABACUS计算引擎]
    end
```

## 2. 项目配置与依赖体系

### 2.1 配置文件详解 (`config/`)

项目的核心配置位于 `config` 目录下，其中 `configure.json` 是智能体的控制中枢。

#### 2.1.1 `configure.json` 核心参数
| 参数字段 | 类型 | 说明 | 示例值 |
| :--- | :--- | :--- | :--- |
| `name` | str | 工具箱唯一标识符 | `"ABACUS"` |
| `version` | str | 工具箱版本号 | `"1.1.10"` |
| `_sif_backend` | str | 关联的 Singularity 容器镜像 | `"abacus:1.0.5"` |
| `_deps` | dict | Python 依赖包配置 (Git URL 或 PyPI) | `{"abacus-agent-tools": {...}}` |
| `knowledge_bases` | list | 关联的 RAG 知识库配置 | `[{"code": "ABACUS", ...}]` |
| `max_tool_call_count` | int | 单次对话最大工具调用深度 | `4` |

#### 2.1.2 系统提示词 (`initial_system_prompt.md`)
定义了 Agent 的角色设定（科研工作流总监）、认知管线（Phase 0-3）、以及必须遵守的工作流程（Mermaid 图）和输出协议。这是智能体"大脑"的元指令。

### 2.2 依赖架构
* **核心依赖**: `abacus-agent-tools` (作为 submodule 集成)
* **计算引擎**: `abacus:1.0.5` (通过 Singularity/Docker 容器调用)
* **基础库**: `ase`, `pymatgen`, `abacustest`

### 2.3 集成模式
* **直接导入**: 通过 `from abacusagent.modules...` 导入功能模块。
* **环境配置**: 使用 `utils.env_setting` 统一管理计算环境（OMP, MPI等）。
* **数据传递**: 通过 `kwargs['tool_data']` 在工具间传递文件路径和关键参数。

## 3. 功能说明与工具详解

本项目目前包含 40+ 个原子化工具，按功能领域分类如下：

### 3.1 结构工程 (Structure Engineering)

负责原子结构的构建、修改、分析和数据库检索。

#### 3.1.1 结构构建 (Builder)
| 维度 | 工具类名 | 所在文件 | 级别 | 功能描述 |
| :--- | :--- | :--- | :--- | :--- |
| **3D** | `stru_basic_simple_bulk` | `stru_3d_builder.py` | L1 | 构建简单体相晶体 (FCC, BCC, Diamond等) |
| **3D** | `stru_basic_wyckoff_bulk` | `stru_3d_builder.py` | L1 | 基于Wyckoff位置构建晶体 |
| **3D** | `stru_basic_spacegroup_crystal`| `stru_3d_builder.py` | L1 | 基于空间群构建晶体 |
| **2D** | `stru_worker_slab` | `stru_2d_builder.py` | L2 | 构建表面模型 (Slab) |
| **2D** | `stru_worker_interface_builder`| `stru_2d_builder.py` | L2 | 构建异质结界面 |
| **2D** | `stru_worker_add_adsorbate` | `stru_2d_builder.py` | L2 | 添加表面吸附质 |
| **1D** | `stru_basic_carbon_nanotube` | `stru_1d_builder.py` | L1 | 构建碳纳米管 (CNT) |
| **1D** | `stru_basic_polymer` | `stru_1d_builder.py` | L1 | 构建一维聚合物链 |
| **0D** | `stru_basic_g2_molecule` | `stru_0d_builder.py` | L1 | 构建G2数据库分子 |

#### 3.1.2 结构修改 (Modifier)
| 工具类名 | 所在文件 | 级别 | 功能描述 |
| :--- | :--- | :--- | :--- |
| `stru_basic_supercell_maker` | `stru_modifier.py` | L1 | 构建超胞 |
| `stru_basic_prim2conv` | `stru_modifier.py` | L1 | 原胞转传统晶胞 |
| `stru_basic_conv2prim` | `stru_modifier.py` | L1 | 传统晶胞转原胞 |
| `stru_basic_defect_creator` | `stru_modifier.py` | L1 | 创建点缺陷 (空位/替换/间隙) |
| `stru_basic_crystal_lattice_swapper`| `stru_modifier.py` | L1 | 交换晶格矢量轴 |

#### 3.1.3 数据库与分析 (Database & Analysis)
| 工具类名 | 所在文件 | 级别 | 功能描述 |
| :--- | :--- | :--- | :--- |
| `stru_worker_mp_searcher` | `stru_database.py` | L2 | 搜索 Materials Project 数据库 |
| `stru_worker_mp_downloader` | `stru_database.py` | L2 | 下载 Materials Project 结构 |
| `stru_worker_identifier` | `stru_identifier.py` | L2 | 结构识别与计算参数建议 (检测真空层、磁性等) |
| `stru_worker_get_adsorption_sites`| `stru_2d_builder.py` | L2 | 识别表面吸附位点 |
| `stru_basic_info` | `stru_reader.py` | L1 | 获取结构基本信息（化学式、晶格等） |
| `stru_basic_detail` | `stru_reader.py` | L1 | 获取结构详细信息（原子坐标等） |
| `stru_basic_selector` | `stru_reader.py` | L1 | 原子选择工具，生成原子索引文件 |

### 3.2 ABACUS 计算流程 (Calculation Workflow)

覆盖从输入准备、任务执行到性质分析的全流程。

#### 3.2.1 输入准备 (Preparation)
| 工具类名 | 所在文件 | 级别 | 功能描述 |
| :--- | :--- | :--- | :--- |
| `abacus_worker_input_prepare` | `abacus_input.py` | L2 | 智能生成 INPUT, STRU, KPT 文件，支持自动参数建议 |
| `abacus_basic_inputs_modifier`| `abacus_modifier.py` | L1 | 修改 INPUT 文件参数 |
| `abacus_basic_stru_modifier` | `abacus_modifier.py` | L1 | 修改 STRU 文件 (如设置磁矩、赝势) |
| `abacus_basic_kpt_generator` | `abacus_modifier.py` | L1 | 生成 KPT 文件 |

#### 3.2.2 任务执行 (Execution)
| 工具类名 | 所在文件 | 级别 | 功能描述 |
| :--- | :--- | :--- | :--- |
| `abacus_worker_scf` | `abacus_scf.py` | L2 | 自洽场 (SCF) 计算 |
| `abacus_worker_relax` | `abacus_relax.py` | L2 | 结构优化 (Relax/Cell-Relax) |
| `abacus_worker_md` | `abacus_md.py` | L2 | 分子动力学 (MD) 模拟 |
| `abacus_basic_runner` | `abacus_run.py` | L1 | 通用 ABACUS 任务执行器 |
| `abacus_basic_data_collector` | `abacus_collector.py` | L1 | ABACUS 计算结果通用收集器 (SCF/Relax/MD) |

#### 3.2.3 电子结构分析 (Electronic Structure)
| 工具类名 | 所在文件 | 级别 | 功能描述 |
| :--- | :--- | :--- | :--- |
| `abacus_worker_band` | `abacus_band.py` | L2 | 能带结构计算与绘图 |
| `abacus_worker_dos` | `abacus_dos.py` | L2 | 态密度 (DOS/PDOS) 计算与绘图 |
| `abacus_worker_work_function` | `abacus_work_function.py` | L2 | 功函数计算 |
| `abacus_worker_elf` | `abacus_elf.py` | L2 | 电子局域函数 (ELF) 计算 |
| `abacus_worker_spin_density` | `abacus_spin_density.py` | L2 | 自旋密度计算 |
| `abacus_worker_charge_diff` | `abacus_charge_diff.py` | L2 | 电荷密度差计算 |
| `abacus_worker_bader` | `abacus_bader.py` | L2 | Bader 电荷分析 |
| `abacus_basic_jdos` | `abacus_jdos.py` | L1 | 联合态密度 (JDOS) |

#### 3.2.4 力学、热学与MD分析
| 工具类名 | 所在文件 | 级别 | 功能描述 |
| :--- | :--- | :--- | :--- |
| `abacus_worker_elastic` | `abacus_elastic.py` | L2 | 弹性常数计算 |
| `abacus_worker_phonon` | `abacus_phonon.py` | L2 | 声子谱与热力学性质 |
| `abacus_worker_eos` | `abacus_eos.py` | L2 | 状态方程 (EOS) 拟合 |
| `abacus_worker_vibration` | `abacus_vibration.py` | L2 | 分子振动频率分析 |
| `abacus_worker_vacancy` | `abacus_vacancy.py` | L2 | 空位形成能计算 |
| `abacus_basic_rdf_calculator` | `abacus_rdf.py` | L1 | 径向分布函数 (RDF) 计算 |

### 3.3 基础工具 (Infrastructure)

| 工具类名 | 所在文件 | 功能描述 |
| :--- | :--- | :--- |
| `file_manager_tool` | `file_manager.py` | 文件读写、复制、查找、正则替换 |
| `bash_tool` | `bash.py` | 执行系统 Shell 命令 |
| `path_retrieval` | `path_tools.py` | 检索历史路径记录 |
| `reasoning_tool` | `reasoning.py` | 调用推理模型辅助决策 |
| `math_*_calculator` | `math_calc.py` | 基础数学运算 (加/减/乘/除/幂/开方) |

## 4. 快速开始 (Quick Start)

本节展示一个典型的 **"建模 -> 计算 -> 分析"** 工作流：计算硅(Si)的能带结构。

### 第一步：构建结构
使用 `stru_basic_simple_bulk` 构建硅的晶体结构。
```python
# User: "帮我建立一个硅的晶体结构"
tool.call({
    "chem_formula": "Si",
    "crystal_structure": "diamond",
    "a": 5.43,
    "output_file": "Si_diamond.cif"
})
```

### 第二步：准备输入文件
使用 `abacus_worker_input_prepare` 生成计算所需的输入文件。
```python
# User: "准备一个SCF计算，使用PBE泛函"
tool.call({
    "stru_file": "Si_diamond.cif",
    "job_type": "scf",
    "dft_functional": "pbe",
    "kspacing": 0.03
})
```

### 第三步：执行计算
使用 `abacus_worker_scf` 运行自洽场计算。
```python
# User: "运行SCF计算"
tool.call({
    "abacus_inputs_dir": "scf_task_directory"  # 上一步生成的目录
})
```

### 第四步：能带计算与分析
使用 `abacus_worker_band` 进行非自洽计算并提取能带。
```python
# User: "计算并绘制能带图"
tool.call({
    "scf_path": "scf_task_directory", # 依赖上一步的电荷密度
    "kpath": "G-X-W-K-G-L"            # 指定高对称点路径
})
```

## 5. API 参考 (API Reference)

以下列出部分核心 L2 工具的关键参数说明。

### 5.1 abacus_worker_input_prepare
准备ABACUS输入文件。
- `stru_file` (str): 结构文件路径 (CIF/POSCAR/STRU)。
- `job_type` (str): 任务类型，可选 `scf`, `relax`, `cell-relax`, `md`。
- `dft_functional` (str): 泛函类型，如 `pbe`, `lda`, `scan`。
- `lcao` (str): 是否使用原子轨道基组，默认 `lzp` (自动匹配)，设为 `pw` 使用平面波。
- `nspin` (int): 自旋极化，1=非磁，2=共线自旋。

### 5.2 abacus_worker_scf / relax
执行计算任务。
- `abacus_inputs_dir` (str): 包含输入文件的目录。
- `n_cpu` (int): 使用CPU核心数。
- `n_gpu` (int): 使用GPU卡数。
- `mpi_mode` (int): 是否使用MPI并行。

### 5.3 stru_worker_mp_searcher
搜索 Materials Project。
- `chem_formula` (str): 化学式，如 "Fe2O3"。
- `elements` (List[str]): 包含元素列表，如 ["Fe", "O"]。
- `search_mode` (str): "formula" 或 "elements"。

### 5.4 abacus_worker_band
能带计算。
- `scf_path` (str): 完成的SCF计算目录（提供电荷密度）。
- `kpath` (str/List): 高对称点路径，如 "G-M-K-G" 或自动生成。
- `energy_range` (List[float]): 能量范围 [min, max]。

## 6. 开发指南

### 6.1 路径管理规范
- **基准目录**: 所有相对路径均基于 `os.getcwd()`。
- **数据隔离**: 工具间传递路径时，优先使用相对路径存入 `kwargs['tool_data']`。
- **绝对路径**: 工具内部操作文件时，建议转为绝对路径 `Path(p).absolute()` 以避免歧义。

### 6.2 异常处理
- 捕获所有 `Exception` 并重新抛出，确保错误信息能被 ATP 框架捕获并反馈给 AI。
- 关键步骤（如文件读写、外部命令执行）需添加 `try-except` 块。

### 6.3 代码风格
- 遵循 PEP 8 规范。
- 保持函数简短，单一职责。
- 必须包含 Docstring，描述参数含义，这是 AI 理解工具的关键。

### 6.4 原子选择规范 (Atom Selection Standard)

本规范旨在解决大语言模型在处理长原子列表时的幻觉问题，并消除 Python 生态 (0-based) 与 ABACUS 生态 (1-based) 之间的索引歧义。

#### 6.4.1 1-based 索引设计原则

**决策依据：**
1.  **ABACUS 原生兼容**：ABACUS 的输入文件（如 `STRU`, `INPUT`）以及输出文件均使用 1-based 索引（从1开始计数）。使用 1-based 索引可以保持与 ABACUS 官方文档和用户习惯的一致性，避免在手动修改文件时产生混淆。
2.  **降低认知负荷**：对于非程序员背景的科研用户，"第1个原子"通常直觉对应索引 1。
3.  **防范 LLM 幻觉**：LLM 在进行 0/1 索引转换时容易出错。统一规定对外交互（Prompt, JSON, 参数）全为 1-based，将转换逻辑封装在代码内部，能显著降低错误率。

**适用场景差异：**
-   **对外交互层 (User/LLM <-> Tool)**：**必须**使用 1-based 索引。包括 JSON 数据文件、工具参数输入、日志输出。
-   **内部实现层 (Tool <-> ASE/Pymatgen)**：**必须**转换为 0-based 索引。ASE 和 Pymatgen 等 Python 库严格遵循 0-based 索引，在调用这些库之前需执行 `idx - 1` 操作。

#### 6.4.2 原子序号处理逻辑

原子序号的传递采用 "Producer-Consumer" 模式，禁止在工具参数中直接传递长整数列表。

**生成规则与唯一性：**
-   **生成器 (Producer)**：统一使用 `stru_basic_selector` 工具。
-   **输入支持**：支持按 `indices` (1-based 列表) 或 `element` (元素符号) 进行选择。
-   **处理流程**：
    1.  读取结构文件（支持 CIF, POSCAR, STRU 等）。
    2.  若按元素选择，遍历原子并提取 0-based 索引，转换为 1-based。
    3.  若按索引选择，校验索引范围 `1 <= idx <= N_atoms`。
    4.  合并选择结果，执行 `sorted(list(set(indices)))` 确保索引唯一且有序。
-   **输出格式**：生成标准 JSON 文件（默认 `atom_selection.json`），包含 `selected_atoms` 字段。

**代码实现示例：**

```python
# Producer: stru_basic_selector 内部逻辑示例
def get_atom_indices(atoms, indices=None, element=None):
    selected = set()
    
    # 1. 按元素选择 (转为 1-based)
    if element:
        for i, atom in enumerate(atoms):
            if atom.symbol == element:
                selected.add(i + 1)
                
    # 2. 按索引选择 (直接使用 1-based)
    if indices:
        n_atoms = len(atoms)
        for idx in indices:
            if 1 <= idx <= n_atoms:
                selected.add(idx)
            else:
                print(f"Warning: Index {idx} out of range [1, {n_atoms}]")
                
    return sorted(list(selected))

# Consumer: 下游工具读取逻辑示例
import json
from pathlib import Path

def read_selection(file_path):
    if not Path(file_path).exists():
        raise FileNotFoundError(f"Selection file not found: {file_path}")
        
    with open(file_path, 'r') as f:
        data = json.load(f)
    return data['selected_atoms'] # 返回 1-based 列表

# 使用示例
indices_1based = read_selection("atom_selection.json")
# 若调用 ASE，需转为 0-based
indices_0based = [i - 1 for i in indices_1based]
```

#### 6.4.3 异常处理与边界条件

1.  **索引越界**：
    -   Producer 必须检查输入索引是否在 `[1, N]` 范围内。
    -   对于越界索引，应打印警告日志并将其忽略，或根据 strict 模式抛出异常。
2.  **空选集**：
    -   若选择结果为空（例如指定了不存在的元素），Producer 应生成包含空列表的 JSON 文件。
    -   Consumer 必须检查 `selected_atoms` 是否为空，并决定是报错还是跳过计算。
3.  **文件缺失**：
    -   Consumer 在读取 JSON 文件前，必须使用 `pathlib.Path.exists()` 检查文件是否存在。若不存在，应抛出清晰的 `FileNotFoundError`，提示用户先调用 `stru_basic_selector`。

### 6.5 Tool 基类接口详解

所有工具必须继承自 `adam_community.tool.Tool`。以下是核心接口定义：

#### 6.5.1 类属性 (Class Attributes)
| 属性名 | 类型 | 说明 | 示例 |
| :--- | :--- | :--- | :--- |
| `DISPLAY_NAME` | str | 工具在 UI 显示的名称 | `"ABACUS SCF计算工具"` |
| `CONDA_ENV` | str | 运行时 Conda 环境 | `"abacus-env"` |
| `SIF` | str | 运行时 Singularity 容器 | `"abacus:1.0.5"` |
| `LEVEL` | int | 工具分层 (1=通用, 2=专用) | `2` |
| `CPU` | int | 默认申请 CPU 核数 | `6` |
| `GPU` | int | 默认申请 GPU 卡数 | `1` |
| `MEM_PER_CPU` | int | 单核内存 (MB) | `4000` |

#### 6.5.2 核心方法 (Core Methods)
1. **`call(self, kwargs)`**
   - **功能**: 执行核心业务逻辑。
   - **输入**: `kwargs['args']` 包含用户参数。
   - **输出**: 无返回值。结果应通过 `kwargs['tool_data']` 传递，日志通过 `print` 输出到 stdout。
   
2. **`inputShow(self, **kwargs)`**
   - **功能**: 生成用户可见的"正在执行"提示。
   - **返回**: 字符串消息。

3. **`outputShow(self, kwargs)`**
   - **功能**: 生成用户可见的执行结果展示。
   - **返回**: `(content_str, file_list)` 元组。`file_list` 中的文件会在 UI 侧边栏展示。

4. **`summary(self, kwargs)`**
   - **功能**: 生成给 LLM 看的执行摘要。
   - **返回**: 字符串。通常包含 stdout/stderr 的关键摘要。

5. **`resAlloc(self, kwargs)`**
   - **功能**: 动态资源申请（可选）。
   - **返回**: 包含 `CPU`/`GPU`/`MEM_PER_CPU`/`PARTITION` 的字典。
   - **Tip**: 可通过 `kwargs['tip']` 返回资源申请提示信息。

### 6.6 工具开发最佳实践

#### 6.6.1 标准开发流程
1. **参数解析**: 从 `kwargs['args']` 获取参数，并设置合理的默认值。
2. **环境设置**: 对于 L2 工具，调用 `setting_abacus_calc_env` 配置 MPI/OMP。
3. **输入校验**: 检查文件是否存在 (`pathlib.Path.exists()`)，参数是否合法。
4. **业务执行**: 
   - 简单任务：直接调用 `ase`/`pymatgen`。
   - 复杂任务：调用 `abacus-agent-tools` 中的功能函数。
5. **结果处理**: 解析计算结果，提取关键指标（能量、带隙等）。
6. **上下文传递**: 将输出路径存入 `kwargs['tool_data']`，供下游工具使用。
7. **路径注册**: 调用 `register_path` 将关键输出文件注册到系统，方便路径检索。

#### 6.6.2 模块交互示例
```python
# 上游工具 (stru_basic_simple_bulk)
output_path = "Si.cif"
kwargs['tool_data'] = {"structure_path": output_path}
register_path(self, kwargs, 'outputs_dir', output_path)

# 中游工具 (stru_basic_selector)
# 读取上游生成的结构，生成原子索引文件
input_stru = kwargs['tool_data'].get('structure_path')
output_json = "atom_selection.json"
kwargs['tool_data'] = {'selection_file': output_json}

# 下游工具 (abacus_worker_vacancy)
# 优先从 kwargs['args'] 获取，若无则尝试从 tool_data 获取
stru_path = kwargs['args'].get('stru_path')
vacancy_index_file = kwargs['args'].get('vacancy_index_file')
```

---
*文档维护者: ABACUS-Agent Team*
*最后更新: 2026-01-16*
