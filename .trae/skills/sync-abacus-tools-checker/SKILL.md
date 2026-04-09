---
name: "sync-abacus-tools-checker"
description: "Executes static analysis to verify compatibility between local ABACUS agent tools and the upstream `abacus-agent-tools` library. Invoke after updating dependencies to detect API mismatches."
---

# Sync ABACUS Tools Checker

This skill encapsulates the dependency verification workflow for the ABACUS Agent. It combines the static analysis logic of `check_abacus_deps.py` with the operational guidelines from `ABACUS_Agent_Sync_Scheme.md`.

## Capabilities

- **Static Analysis**: Scans local tool files (`abacus_*.py`) and upstream library source (`deps/abacus-agent-tools`) without execution.
- **Signature Verification**: Checks function calls against definitions for:
  - Unknown arguments (removed or renamed parameters).
  - Type mismatches (e.g., passing `str` where `int` is expected).
  - Missing required arguments.
- **Return Value Tracking**: Infers return keys from library functions and verifies their usage in downstream tools.

## Usage

### 1. Run Verification

Execute the checker to scan for compatibility issues:

```bash
python3 scripts/check_abacus_deps.py
```

### 2. Interpret Results

- **[OK]**: No issues found.
- **[WARNING]**: Potential issues (e.g., missing arguments that might have defaults, or return keys that couldn't be statically inferred). Manual review recommended.
- **[ERROR]**: Definite mismatches (e.g., `Unknown arguments`, `Argument Type Mismatch`, `Invalid Key Access`). **Must fix.**

## Workflow Integration

Use this skill as part of the dependency update cycle:

1. **Sync Dependency**: Use `git-sync-branch` or `sync_abacus_agent_tools.sh` to update `deps/abacus-agent-tools`.
2. **Run Checker**: Invoke this skill (`python3 scripts/check_abacus_deps.py`).
3. **Fix Issues**: Modify `abacus_*.py` files based on `[ERROR]` reports.
4. **Commit**: Commit both the submodule update and the tool adaptations.

## Implementation Details

The underlying script (`check_abacus_deps.py`) uses Python's `ast` module to build a function registry from the upstream library and then traverses the AST of local tools to validate calls.

### Core Logic
1. **Library Scanning**: Parses `deps/abacus-agent-tools/src` to build `LibraryFunctionInfo` objects (args, types, return keys).
2. **Tool Visitor**: Visits `Call`, `Assign`, and `Subscript` nodes in `abacus_*.py`.
3. **Validation**: Compares call sites against the registry.

## References

- **Script Source**: [check_abacus_deps.py](file:///home/james/WORK/ABACUS-Agent/Sidereus-Adam/adam-tools/toolbox/ABACUS/scripts/check_abacus_deps.py)
- **Documentation**: [ABACUS_Agent_Sync_Scheme.md](file:///home/james/WORK/ABACUS-Agent/Sidereus-Adam/adam-tools/toolbox/ABACUS/.trae/documents/ABACUS_Agent_Sync_Scheme.md)