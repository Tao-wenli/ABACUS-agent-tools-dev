---
name: "atp-developer-guide"
description: "Comprehensive guide for developing, debugging, and optimizing ATP (Adam Tool Protocol) compliant tools for the ABACUS agent system. Invoke when creating new tools, refactoring existing ones, or troubleshooting tool integration issues."
---

# ATP Developer Guide

This skill provides a standardized framework for developing tools within the ABACUS Agent ecosystem using the Adam Tool Protocol (ATP).

## Core Philosophy
Follow **The Zen of Python**: Explicit, Simple, Readable.
- **L2 Tools**: Specialized, domain-specific (e.g., SCF, Band Structure), which are always named as `*_worker_*` and have `LEVEL = 2`.
- **L1 Tools**: General-purpose, reusable (e.g., Structure Builder, Data Collector), which are always named as `*_basic_*` and have `LEVEL = 1`.
- **L0 Tools**: Infrastructure (e.g., File I/O, Math).

## Development Framework

### 1. Basic Structure
All tools must inherit from `adam_community.tool.Tool`.

```python
from adam_community.tool import Tool
import os
from pathlib import Path

class my_tool_name(Tool, calltype="python"):
    """
    [Description of what the tool does]

    Args:
        arg1 (type): [PATH_REQUIRED] Description.
        arg2 (type): Description.
    
    Raises:
        FileNotFoundError: Condition.
        RuntimeError: Condition.
    """
    # Metadata
    DISPLAY_NAME = "My Tool Name"
    CONDA_ENV = 'abacus-env'
    SIF = "abacus:1.0.5"
    LEVEL = 1  # 1=General, 2=Specialized
    
    # Resource Defaults
    CPU = 6
    GPU = 1
    MEM_PER_CPU = 4000
    PARTITION = "gpu"

    def call(self, kwargs):
        # Implementation
        pass

    def inputShow(self, **kwargs):
        return f"Executing {self.DISPLAY_NAME}..."

    def outputShow(self, kwargs):
        return f"{kwargs['stdout']}", []

    def summary(self, kwargs):
        return f"Execution summary: {kwargs['stdout']}"
```

### 2. Key Methods Implementation

#### `call(self, kwargs)`
- **Input**: `kwargs['args']` contains user parameters.
- **Logic**:
  - Parse and validate arguments.
  - Set up environment: `setting_abacus_calc_env(n_cpu=..., n_gpu=..., mpi_mode=...)`.
  - Execute core logic (call `abacus-agent-tools` or `ase`/`pymatgen`).
  - Handle exceptions explicitly.
  - Store results in `kwargs['tool_data']` (max 8MB strings).
  - Register output paths: `register_path(self, kwargs, 'key', path)`.

#### `resAlloc(self, kwargs)`
Required for tools using ABACUS calculation resources.

```python
def resAlloc(self, kwargs):
    n_cpu = kwargs['args'].get('n_cpu', self.CPU)
    n_gpu = kwargs['args'].get('n_gpu', self.GPU)
    mem_per_cpu = kwargs['args'].get('mem_per_cpu', self.MEM_PER_CPU)
    partition = kwargs['args'].get('partition', self.PARTITION)
    
    kwargs['tip'] = f"Hardware: {n_cpu} CPU, {n_gpu} GPU, {mem_per_cpu} MB MEM."
    
    return {
        "CPU": n_cpu,
        "MEM_PER_CPU": mem_per_cpu,
        "GPU": n_gpu,
        "PARTITION": partition
    }
```

### 3. Best Practices

#### Path Handling
- Always use absolute paths for internal operations: `Path(p).absolute()`.
- Use relative paths for `tool_data` and display: `os.path.relpath(p, os.getcwd())`.
- Validate existence: `if not Path(p).exists(): raise FileNotFoundError(...)`.

#### Atom Selection (1-based Indexing)
- **External Interface (User/LLM)**: Always use **1-based** indexing.
- **Internal Logic (ASE/Pymatgen)**: Convert to **0-based** (`idx - 1`).
- **Producer**: Use `stru_basic_selector` to generate selection files.
- **Consumer**: Read selection files and process indices.

#### Error Handling
- Use `try-except` blocks for external calls.
- Raise informative exceptions (`RuntimeError`, `ValueError`, `FileNotFoundError`).
- Ensure error messages are propagated to the LLM via `summary`.

## Debugging & Verification

1. **Static Analysis**: Check method signatures and docstrings.
2. **Unit Testing**: 
   - Verify argument parsing.
   - Mock external calls to `abacus-agent-tools`.
   - Test edge cases (missing files, invalid inputs).
3. **Integration Testing**:
   - Run the tool in the actual environment.
   - Verify `tool_data` passing between tools.
   - Check `resAlloc` resource request vs actual usage.

## Reference Documentation

- **Project Guide**: [ABACUS智能体项目开发者文档.md](.trae/documents/ABACUS智能体项目开发者文档.md)
- **ATP Rules**: [ATP_rules.md](.trae/documents/ATP_rules.md)