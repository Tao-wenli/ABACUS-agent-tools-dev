from adam_community.tool import Tool

import io
import json
import os
import glob
import re
from pathlib import Path
from utils.path_registry import register_path
from utils.atom_selection import load_selected_atoms


def _resolve_stru_path(abacus_inputs_dir: str) -> Path:
    """Resolve an existing STRU file from a provided input directory or file path.

    Supported inputs:
    - a directory containing STRU
    - a direct path to STRU / *.stru
    - a parent directory that contains a single STRU in common child folders

    Raises a user-friendly FileNotFoundError with guidance when no STRU is found.
    """
    raw = Path(abacus_inputs_dir).absolute()

    # Direct file path support
    if raw.is_file():
        if raw.name == "STRU" or raw.suffix.lower() == ".stru":
            return raw
        raise FileNotFoundError(
            f"提供的 abacus_inputs_dir 指向文件，但不是 STRU 文件：{raw}"
        )

    task_dir = raw
    common_candidates = [
        task_dir / "STRU",
        task_dir / "inputs" / "STRU",
        task_dir / "abacus_inputs" / "STRU",
        task_dir / "input" / "STRU",
    ]
    for p in common_candidates:
        if p.exists() and p.is_file():
            return p

    # Fallback: shallow recursive search for STRU-like files
    found = []
    patterns = ["STRU", "*.stru", "*/STRU", "*/*.stru", "*/*/STRU", "*/*/*.stru"]
    for pattern in patterns:
        found.extend(task_dir.glob(pattern))
    # de-duplicate and keep files only
    unique = []
    seen = set()
    for p in found:
        try:
            rp = p.resolve()
        except Exception:
            rp = p
        if p.is_file() and rp not in seen:
            seen.add(rp)
            unique.append(p)

    if len(unique) == 1:
        return unique[0]
    if len(unique) > 1:
        preview = "\n".join(f"- {str(p)}" for p in unique[:10])
        more = "" if len(unique) <= 10 else f"\n... 另有 {len(unique)-10} 个候选"
        raise FileNotFoundError(
            f"找到多个可能的 STRU 文件，请显式传入真正的 abacus_inputs_dir 或 STRU 文件路径。\n{preview}{more}"
        )

    # Helpful diagnostics for common user mistakes
    poscar_like = []
    for pattern in ["POSCAR", "CONTCAR", "*.vasp", "*/POSCAR", "*/CONTCAR", "*/*.vasp"]:
        poscar_like.extend([p for p in task_dir.glob(pattern) if p.is_file()])
    json_like = [p for p in task_dir.glob("*.json") if p.is_file()]

    details = [f"当前目录：{task_dir}"]
    if poscar_like:
        details.append("发现了 POSCAR/CONTCAR/vasp 文件：")
        details.extend(f"- {p}" for p in poscar_like[:10])
        details.append("这说明你当前传入的更像是原始结构上传目录，而不是已准备好的 ABACUS 输入目录。")
        details.append("请先执行输入准备工具生成 STRU，或直接传入真正包含 STRU 的 abacus_inputs_dir。")
    elif json_like:
        details.append("当前目录中主要是 JSON 文件，像是选择结果/建议参数文件，而不是 ABACUS 输入目录。")
        details.extend(f"- {p}" for p in json_like[:10])
    else:
        details.append("在常见位置及浅层子目录中均未找到 STRU。")

    raise FileNotFoundError("未找到STRU文件。\n" + "\n".join(details))


def _resolve_inputs_dir_from_stru(stru_path: Path) -> Path:
    """Return the containing directory of the resolved STRU file."""
    return stru_path.parent


def _parse_site_magmoms_arg(raw):
    if raw in (None, "", {}):
        return {}
    if isinstance(raw, dict):
        return {int(k): float(v) for k, v in raw.items()}
    if isinstance(raw, (list, tuple)):
        return {i: float(v) for i, v in enumerate(raw, start=1)}
    text = str(raw).strip()
    if not text:
        return {}
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return {int(k): float(v) for k, v in parsed.items()}
        if isinstance(parsed, (list, tuple)):
            return {i: float(v) for i, v in enumerate(parsed, start=1)}
    except Exception:
        pass
    parts = [p.strip() for p in re.split(r"[;,\s]+", text) if p.strip()]
    return {i: float(v) for i, v in enumerate(parts, start=1)}


from utils.kpt_logic import apply_kpt_policy, resolve_kpt_policy

class abacus_basic_stru_editor(Tool, calltype="python"):
    """
    用于直接编辑 ABACUS 结构文件 STRU 的 L1 工具。主要支持原子属性的编辑，包括固定原子位置（m标签）和设置初始磁矩（mag标签）。
    该工具以计算输入目录为参数，编辑目录下的STRU文件，需要先准备好计算输入目录再调用。
    **注意**：本工具支持基于 **1-based全局索引** 的原子选择或 **元素名称** 选择。
    
    Args:
        abacus_inputs_dir (str): [PATH_REQUIRED] 必需。ABACUS计算任务路径，其中存放有STRU文件。
        atom_indices_file (str, optional): [PATH_REQUIRED] 可选，包含要编辑的原子索引的JSON文件路径（由 stru_basic_selector 生成）。
            - 若提供此文件且文件存在，工具将仅编辑文件中列出的原子。
            - 若**未提供**此参数（或文件不存在），工具将默认选中结构中的**所有原子**。这允许对特定元素进行全局编辑（如设置所有Fe原子的磁矩）。
        fix (List[int] | int, optional): 设置选中原子是否固定。
            逻辑与ABACUS m标签相反，符合直觉：
            - 1: 固定 (对应 m 0 0 0 )
            - 0: 放开 (对应 m 1 1 1 )
            - 列表 [1, 0, 1]: 固定x, 放开y, 固定z (对应 m 0 1 0)
        mag (Dict[str, float], optional): 设置选中原子的初始磁矩值。
            - 这是一个字典，键为元素名称（如 "Fe"），值为磁矩（如 3.0）。
            - 工具将遍历所有**选中**的原子，若原子的元素名称在字典中，则将其磁矩设置为对应的值。
            - 示例: {'Fe': 3.0, 'Ni': 0.0}
    
    Raises:
        FileNotFoundError: 如果STRU文件不存在。
        RuntimeError: 如果STRU文件解析或编辑失败。
    """
    DISPLAY_NAME = "ABACUS STRU直接编辑工具"
    CONDA_ENV = 'abacus-env'
    NETWORK = False
    collection_name = "ABACUS"
    PARTITION = "cpu"
    SIF = "abacus:1.0.5"
    LEVEL = 1

    def call(self, kwargs):
        print("任务母目录：" + os.getcwd())
        abacus_inputs_dir = kwargs['args'].get('abacus_inputs_dir')
        atom_indices_file = kwargs['args'].get('atom_indices_file')
        fix = kwargs['args'].get('fix')
        mag = kwargs['args'].get('mag')
        site_magmoms = _parse_site_magmoms_arg(kwargs['args'].get('site_magmoms'))
        
        if not abacus_inputs_dir:
             raise FileNotFoundError("未提供abacus_inputs_dir")
        
        # Validation for selection method
        indices_set = None # Default to None, which means "Select All"
        
        if atom_indices_file:
            if os.path.exists(atom_indices_file):
                try:
                    atom_indices = load_selected_atoms(atom_indices_file, required=True)
                    
                    # Validation
                    if not isinstance(atom_indices, list):
                        raise ValueError(f"atom_indices must be a list, got {type(atom_indices)}")
                    
                    # Convert to set for O(1) lookup
                    try:
                        indices_set = set(int(idx) for idx in atom_indices)
                    except ValueError:
                        raise ValueError("All values in atom_indices must be integers.")
                    
                    if any(idx < 1 for idx in indices_set):
                        raise ValueError("atom_indices must contain 1-based positive integers.")
                    
                    print(f"已加载原子索引文件，将编辑 {len(indices_set)} 个选中原子。")
                        
                except Exception as e:
                    raise RuntimeError(f"Failed to read atoms from file {atom_indices_file}: {e}")
            else:
                print(f"Warning: atom_indices_file '{atom_indices_file}' 不存在。将默认选中**所有**原子。")
                indices_set = None
        else:
            print("未提供 atom_indices_file，将默认选中**所有**原子。")
            indices_set = None

        stru_path = _resolve_stru_path(abacus_inputs_dir)
        task_dir = _resolve_inputs_dir_from_stru(stru_path)
            
        with open(stru_path, 'r') as f:
            lines = f.readlines()
            
        new_lines = []
        i = 0
        
        # State variables
        atoms_left_to_read = 0
        state = "SEARCH_BLOCK" # SEARCH_BLOCK, EXPECT_LABEL, EXPECT_MAG, EXPECT_COUNT, READING_ATOMS
        global_atom_index = 0
        current_label = None
        mag_counters = {}
        mag_counters = {}
        
        while i < len(lines):
            line = lines[i]
            stripped_line = line.strip()
            
            if state == "SEARCH_BLOCK":
                new_lines.append(line)
                if stripped_line.startswith('ATOMIC_POSITIONS'):
                    state = "EXPECT_TYPE_OR_LABEL"
                i += 1
                continue
                
            if state == "EXPECT_TYPE_OR_LABEL":
                new_lines.append(line)
                if not stripped_line or stripped_line.startswith('#'):
                    i += 1
                    continue
                
                # Check if it specifies coordinate type
                if stripped_line.split('#')[0].strip() in ['Direct', 'Cartesian']:
                    state = "EXPECT_LABEL" # Next should be label
                else:
                    state = "EXPECT_MAG"
                i += 1
                continue
            
            if state == "EXPECT_LABEL":
                if not stripped_line or stripped_line.startswith('#'):
                    new_lines.append(line)
                    i += 1
                    continue
                
                # This should be the element label
                current_label = stripped_line.split('#')[0].strip()
                new_lines.append(line)
                state = "EXPECT_MAG"
                i += 1
                continue
                
            if state == "EXPECT_MAG":
                new_lines.append(line)
                if not stripped_line or stripped_line.startswith('#'):
                    i += 1
                    continue
                state = "EXPECT_COUNT"
                i += 1
                continue
                
            if state == "EXPECT_COUNT":
                new_lines.append(line)
                if not stripped_line or stripped_line.startswith('#'):
                    i += 1
                    continue
                try:
                    count_part = stripped_line.split('#')[0].strip()
                    atoms_left_to_read = int(count_part)
                    state = "READING_ATOMS"
                except ValueError:
                    print(f"Warning: Could not parse atom count from line: {line}")
                    state = "EXPECT_LABEL"
                i += 1
                continue
                
            if state == "READING_ATOMS":
                if atoms_left_to_read > 0:
                    if not stripped_line or stripped_line.startswith('#'):
                        new_lines.append(line)
                        i += 1
                        continue
                        
                    # Process atom line
                    global_atom_index += 1
                    
                    is_selected = False
                    # Check index
                    if indices_set is None:
                        is_selected = True
                    elif global_atom_index in indices_set:
                        is_selected = True
                        
                    new_line = self._process_line_by_keeping_format(line, fix, mag, site_magmoms, is_selected, current_label, global_atom_index, mag_counters)
                    new_lines.append(new_line)
                    
                    atoms_left_to_read -= 1
                    i += 1
                    
                    if atoms_left_to_read == 0:
                        state = "EXPECT_LABEL"
                        current_label = None
                else:
                    state = "EXPECT_LABEL"
                    current_label = None
                    continue

        # Check if any rules referenced non-existent atoms
        if indices_set is not None:
            max_requested = max(indices_set) if indices_set else 0
            if max_requested > global_atom_index:
                 print(f"Warning: Requested atom index {max_requested}, but only {global_atom_index} atoms were found.")
        
        # Write back
        modified_stru_file = str(task_dir / 'STRU')
        with open(modified_stru_file, 'w') as f:
            f.writelines(new_lines)
            
        rel_stru = os.path.relpath(modified_stru_file, os.getcwd())
        rel_task_dir = os.path.relpath(str(task_dir), os.getcwd())
        kwargs['tool_data'] = {'modified_stru_file': rel_stru, 'abacus_inputs_dir': rel_task_dir}
        register_path(self, kwargs, 'inputs_dir', rel_task_dir)
        
        print("\n### ABACUS STRU 编辑报告")
        print(f"**编辑后的文件**: {rel_stru}")
        print(f"**处理的原子总数**: {global_atom_index}")
        
    def _process_line_by_keeping_format(self, line, fix_arg, mag_arg, site_magmoms_arg, is_selected, element_label, global_atom_index, mag_counters):
        """
        Parse and reconstruct the atom line while preserving formatting and m-tag style (explicit/implicit).
        """
        # Separate comment
        content_part = line
        comment_part = ""
        if '#' in line:
            parts = line.split('#', 1)
            content_part = parts[0]
            comment_part = '#' + parts[1]
        
        # Tokenize content part including whitespace
        tokens = re.split(r'(\s+)', content_part)
        
        # Identify non-whitespace tokens
        non_space_indices = [i for i, t in enumerate(tokens) if t.strip()]
        
        if len(non_space_indices) < 3:
            return line
            
        # 1. Coordinates
        coord_indices = non_space_indices[:3]
        
        # 2. Scan for m and mag
        m_start_idx = -1 # Index of 'm' keyword or first int of implicit m
        m_indices = [] # Indices of the 3 values
        
        mag_key_idx = -1
        mag_val_idx = -1
        
        i = 3
        while i < len(non_space_indices):
            idx = non_space_indices[i]
            token = tokens[idx]
            
            if token == 'm':
                if i + 3 < len(non_space_indices):
                    m_indices = [non_space_indices[j] for j in range(i+1, i+4)]
                    i += 4
                    continue
            elif token == 'mag':
                mag_key_idx = idx
                if i + 1 < len(non_space_indices):
                    mag_val_idx = non_space_indices[i+1]
                    i += 2
                    continue
            else:
                # Check for implicit m (3 integers 0/1)
                if not m_indices and mag_key_idx == -1:
                    if i + 2 < len(non_space_indices):
                        candidates_indices = [non_space_indices[j] for j in range(i, i+3)]
                        candidates = [tokens[k] for k in candidates_indices]
                        try:
                            vals = [int(c) for c in candidates]
                            if all(v in (0, 1) for v in vals):
                                m_start_idx = idx
                                m_indices = candidates_indices
                                i += 3
                                continue
                        except ValueError:
                            pass
            i += 1
            
        # Determine target values if selected
        final_fix = None
        final_mag = None

        if is_selected:
            if fix_arg is not None:
                if isinstance(fix_arg, int):
                    val = 0 if fix_arg else 1
                    final_fix = [val, val, val]
                elif isinstance(fix_arg, list) and len(fix_arg) == 3:
                    final_fix = []
                    for f in fix_arg:
                        final_fix.append(0 if f else 1)

            if global_atom_index in (site_magmoms_arg or {}):
                final_mag = float(site_magmoms_arg[global_atom_index])
            elif mag_arg is not None:
                if isinstance(mag_arg, dict):
                    if element_label in mag_arg:
                        value = mag_arg[element_label]
                        if isinstance(value, (list, tuple)):
                            idx = mag_counters.get(element_label, 0)
                            if len(value) > 0:
                                if idx < len(value):
                                    final_mag = float(value[idx])
                                else:
                                    final_mag = float(value[-1])
                                mag_counters[element_label] = idx + 1
                        else:
                            final_mag = float(value)
                else:
                    final_mag = float(mag_arg)

        # Edit Fix
        if final_fix is not None:
            fix_strs = [str(x) for x in final_fix]
            
            if m_indices:
                # Update existing values
                for k, idx in enumerate(m_indices):
                    tokens[idx] = fix_strs[k]
            else:
                # Insert new fix values after coordinates
                insert_pos = coord_indices[-1] + 1
                
                # Determine separator to use
                sep = " "
                if coord_indices[-1] > 0:
                    prev = tokens[coord_indices[-1] - 1]
                    if prev.isspace():
                        sep = prev
                
                # Construct tokens to insert
                to_insert = []
                for v in fix_strs:
                    to_insert.append(sep)
                    to_insert.append(v)
                    
                tokens[insert_pos:insert_pos] = to_insert
                
                # Adjust mag indices if they were after insertion
                shift = len(to_insert)
                if mag_key_idx != -1 and mag_key_idx >= insert_pos:
                    mag_key_idx += shift
                if mag_val_idx != -1 and mag_val_idx >= insert_pos:
                    mag_val_idx += shift

        # Edit Mag
        if final_mag is not None:
            mag_str = f"{float(final_mag):.8f}"
            if mag_val_idx != -1:
                tokens[mag_val_idx] = mag_str
            else:
                # Insert mag at end of valid content
                last_token_idx = -1
                for i in range(len(tokens)-1, -1, -1):
                    if tokens[i].strip():
                        last_token_idx = i
                        break
                
                insert_pos = last_token_idx + 1
                sep = " "
                if last_token_idx > 0 and tokens[last_token_idx-1].isspace():
                    sep = tokens[last_token_idx-1]
                
                to_insert = [sep, "mag", sep, mag_str]
                tokens[insert_pos:insert_pos] = to_insert

        return "".join(tokens) + comment_part

    def inputShow(self, **kwargs):
        args = kwargs.get('args', {})
        return f"正在根据用户需求编辑ABACUS结构文件STRU。参数：{args}"
        
    def outputShow(self, kwargs):
        files = []
        if 'tool_data' in kwargs:
            if 'modified_stru_file' in kwargs['tool_data']:
                files.append(kwargs['tool_data']['modified_stru_file'])
        return f"{kwargs['stdout']}", files
    
    def summary(self, kwargs):
        report = report = "stdout: " + kwargs["stdout"] + "\n" + "stderr: " + kwargs["stderr"] + "\n"
        return f"STRU文件编辑完成，任务报告：{report}" 



class abacus_basic_kpt_generator(Tool, calltype="python"):
    """
    用于生成或替换 ABACUS KPT 文件的 L1 工具。

    该工具现在支持 4 种统一的 K 点入口，优先级为：
    1. kpt_file  : 直接采用用户提供的现成 KPT 文件
    2. k_points  : 显式指定网格，例如 [2, 1, 1] 或 "2x1x1"
    3. gamma_only: 生成 1x1x1 的 Gamma 点 KPT
    4. kspacing  : 根据 STRU 晶格信息自动换算为显式 KPT 网格

    Args:
        abacus_inputs_dir (str): [PATH_REQUIRED] 必需。ABACUS 计算任务路径，其中至少应包含 STRU，通常也会包含 INPUT。
        kpt_file (str, optional): [PATH_REQUIRED] 用户上传/指定的现成 KPT 文件路径。
        k_points (List[int] | str, optional): 显式 K 点网格，例如 [2, 1, 1] 或 "2x1x1"。
        gamma_only (int, optional): 是否采用 Gamma 点，取值 0/1。
        kspacing (List[float] | float | str, optional): K 点间距参数（bohr^-1），支持单值或三值。

    Raises:
        FileNotFoundError: 若输入目录或 STRU/KPT 文件路径不存在。
        ValueError: 若 K 点参数不合法。
        RuntimeError: 若 KPT 写入失败。
    """
    DISPLAY_NAME = "ABACUS KPT生成工具"
    CONDA_ENV = 'abacus-env'
    NETWORK = False
    collection_name = "ABACUS"
    PARTITION = "cpu"
    SIF = "abacus:1.0.5"
    LEVEL = 1

    def argsDefine(self):
        return [
            {
                "name": "abacus_inputs_dir",
                "type": "str",
                "required": True,
                "default": "",
                "desc": "ABACUS 输入目录，目录下应包含 STRU，生成后的 KPT 将写入该目录。"
            },
            {
                "name": "kpt_file",
                "type": "str",
                "required": False,
                "default": "",
                "desc": "外部 KPT 文件路径。提供后优先直接复制该文件作为最终 KPT。"
            },
            {
                "name": "k_points",
                "type": "str",
                "required": False,
                "default": "",
                "desc": "显式 K 点网格，建议传形如 '6 1 6'、'6x1x6' 或 '[6,1,6]' 的字符串。"
            },
            {
                "name": "gamma_only",
                "type": "int",
                "required": False,
                "default": 0,
                "desc": "是否采用 Gamma-only 模式，取值 0/1。"
            },
            {
                "name": "kspacing",
                "type": "str",
                "required": False,
                "default": "",
                "desc": "K 点间距参数，支持单值或三值字符串，例如 '0.14 1 0.14'。"
            }
        ]

    def call(self, kwargs):
        print("任务母目录：" + os.getcwd())
        abacus_inputs_dir = kwargs['args'].get('abacus_inputs_dir')

        if not abacus_inputs_dir:
            raise FileNotFoundError("未提供abacus_inputs_dir")
        task_dir = Path(abacus_inputs_dir).absolute()
        if not task_dir.exists():
            raise FileNotFoundError(f"未找到输入目录：{task_dir}")

        policy = resolve_kpt_policy(kwargs.get('args', {}), kwargs.get('args', {}))
        if policy.get('strategy') == 'keep_existing':
            raise ValueError("未检测到可用于生成 KPT 的参数，请至少提供 kpt_file / k_points / gamma_only / kspacing 之一。")

        report = apply_kpt_policy(str(task_dir), policy)

        kpt_path = task_dir / 'KPT'
        rel_kpt = os.path.relpath(str(kpt_path), os.getcwd())
        kwargs['tool_data'] = {
            'generated_kpt_file': rel_kpt,
            'kpt_strategy': report.get('strategy'),
        }
        register_path(self, kwargs, 'inputs_dir', os.path.relpath(str(task_dir), os.getcwd()))

        print("\n### ABACUS K点生成报告")
        print(f"**生成的文件**: {rel_kpt}")
        print(f"**采用的策略**: {report.get('strategy')}")
        print(f"**说明**: {report.get('message', '')}")

        if report.get('source_kpt_file'):
            print(f"**外部KPT来源**: {report.get('source_kpt_file')}")

        if report.get('grid'):
            print(f"**最终网格**: {report.get('grid')[0]} {report.get('grid')[1]} {report.get('grid')[2]}")

        if report.get('kspacing') and report.get('b_norms'):
            print("\n#### 网格换算详情")
            print("| 方向 | 倒空间模长 (bohr^-1) | K点间距 (bohr^-1) | 网格点数 |")
            print("| :--- | :--- | :--- | :--- |")
            dirs = ['A', 'B', 'C']
            for i in range(3):
                print(f"| {dirs[i]} | {report['b_norms'][i]:.4f} | {report['kspacing'][i]:.4f} | {report['grid'][i]} |")

    def inputShow(self, **kwargs):
        return f"将根据统一 KPT 逻辑生成/替换 KPT 文件，输入参数：{kwargs['args']}。"

    def outputShow(self, kwargs):
        files = []
        tool_data = kwargs.get('tool_data', {})
        if tool_data.get('generated_kpt_file') and os.path.exists(tool_data.get('generated_kpt_file')):
            files.append(tool_data.get('generated_kpt_file'))
        return f"{kwargs['stdout']}", files

    def summary(self, kwargs):
        report = "stdout: " + kwargs["stdout"] + "\n" + "stderr: " + kwargs["stderr"] + "\n"
        return f"KPT文件生成情况：{report}，请你总结最终采用的是哪一种 K 点策略（kpt_file / k_points / gamma_only / kspacing），并提醒用户核查 KPT 文件与 INPUT 文件是否一致。"
