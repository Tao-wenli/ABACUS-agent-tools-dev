---
name: "sync-abacus-tools"
description: "Automates Git synchronization for abacus-agent-tools submodule. Invoke when updating tools, merging upstream changes, or syncing the agent environment."
---

# Sync Abacus Agent Tools

This skill encapsulates the workflow for synchronizing the `abacus-agent-tools` submodule with the upstream repository (`deepmodeling/abacus-agent-tools`).

## Capabilities
- **Auto-Configuration**: Adds `upstream` remote if missing.
- **Update Fetching**: Fetches latest `develop` branch from upstream.
- **Safe Merging**: Merges upstream changes into the project-specific `sidereus-adam` branch.
- **State Validation**: Checks for uncommitted changes before processing.

## Usage

To perform the synchronization, execute the bundled script:

```bash
bash scripts/sync_abacus_agent_tools.sh
```

## Workflow Details

1. **Initialization**: Checks if the submodule is initialized; initializes if necessary.
2. **Remote Setup**: Verifies `upstream` remote exists; adds it if not.
3. **Fetch & Merge**: 
   - `git fetch upstream`
   - `git merge upstream/develop`
4. **Push**: Pushes the updated `sidereus-adam` branch to `origin`.

## Troubleshooting

### Merge Conflicts
If the script fails due to conflicts:
1. Navigate to the submodule: `cd deps/abacus-agent-tools` (or `adam-tools/toolbox/ABACUS/deps/abacus-agent-tools`)
2. Resolve conflicts manually in the affected files.
3. Commit the resolution: `git commit -m "Resolve merge conflicts"`
4. Push manually: `git push origin sidereus-adam`

### "Not a git repository" Error
Ensure you are running the command from the root of the project (`ABACUS` directory).

### Permission Errors
Ensure `scripts/sync_abacus_agent_tools.sh` has execution permissions:
```bash
chmod +x scripts/sync_abacus_agent_tools.sh
```


## References

- **Script**: [sync_abacus_agent_tools.sh](file:///home/james/WORK/ABACUS-Agent/Sidereus-Adam/adam-tools/toolbox/ABACUS/scripts/sync_abacus_agent_tools.sh) - The execution logic.
- **Documentation**: [Git同步指南.md](file:///home/james/WORK/ABACUS-Agent/Sidereus-Adam/adam-tools/toolbox/ABACUS/.trae/documents/ABACUS-agent-tools_Git同步指南.md) - Detailed synchronization strategy and background.
