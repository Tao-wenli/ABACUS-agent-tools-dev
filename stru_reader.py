from adam_community.tool import Tool
from utils.stru_read import read_structure, get_atoms_detail, print_structure_info
from utils.path_registry import register_path
import os
import json
import numpy as np
from pathlib import Path

import re

_SUGGESTION_JSON_RE = re.compile(r"^(?P<base>.+?)_inputs_suggest(?:_\d+)?\.json$", re.IGNORECASE)


def _resolve_structure_input_path(structure_path: str):
    raw_path = Path(structure_path).absolute()
    notices = []
    if raw_path.suffix.lower() == '.json' and _SUGGESTION_JSON_RE.match(raw_path.name):
        base_name = _SUGGESTION_JSON_RE.match(raw_path.name).group('base')
        candidates = [
            raw_path.parent / base_name,
            raw_path.parent / f"{base_name}.stru",
            raw_path.parent / f"{base_name}.vasp",
            raw_path.parent / f"{base_name}.poscar",
            raw_path.parent / f"{base_name}.cif",
            raw_path.parent / f"{base_name}.xyz",
        ]
        for cand in candidates:
            if cand.exists():
                notices.append(f"检测到传入的是建议参数 JSON，已自动切换为同目录结构文件: {cand.name}")
                return cand, notices
        raise ValueError(
            f"传入的是建议参数 JSON，而不是结构文件: {raw_path.name}。"
            f"请把 structure_path 改为对应的 POSCAR/STRU/CIF 文件。"
        )
    return raw_path, notices


class stru_basic_info(Tool, calltype="python"):
    """
    读取结构文件并输出结构基本信息（不包含具体原子坐标）的 L1 工具。该工具用于快速获取结构的化学式、晶格常数、对称性、结构类型等摘要信息。。如果用户用上传结构直接开展计算任务，则无需调用此工具，直接调用 `stru_worker_identifier` 即可。否则，在用户上传结构文件后，必须调用此工具确认上传结构信息。
    
    Args:
        structure_path (str): [PATH_REQUIRED] 必需。 结构文件路径。支持 cif, poscar, stru, xyz 等常见格式。
        note (str): 必需，对结构文件的备注，用于路径登记。
    """
    DESCRIPTION = "读取结构文件并输出结构基本信息，支持常见结构格式，并对上传结构路径进行自动解析。"
    DISPLAY_NAME = "结构基本信息获取工具"
    CONDA_ENV = 'abacus-env'
    SIF = "abacus:1.0.5"
    LEVEL = 1
    CPU = 1

    def call(self, kwargs):
        cwd = os.getcwd()
        structure_path = kwargs['args'].get('structure_path')
        
        if not structure_path:
            raise ValueError("'structure_path' is required.")
        
        structure_abs, path_notices = _resolve_structure_input_path(structure_path)
        for _msg in path_notices:
            print(f"Notice: {_msg}")

        if not structure_abs.exists():
            raise FileNotFoundError(f"Structure file not found: {structure_abs}")
            
        try:
            # check_info=True 以获取基础结构信息 (如 formula, pbc 等)
            atoms, stru_info = read_structure(str(structure_abs), check_info=True)
            
            if atoms is None:
                raise ValueError(f"Failed to read structure from {structure_abs}")
            
            # 直接输出结构信息
            print_structure_info(stru_info)

            # 登记路径
            register_path(self, kwargs, 'inputs_dir', structure_path)
            
        except Exception as e:
            raise RuntimeError(f"Error reading structure info from {structure_abs.name}: {e}")

    def inputShow(self, **kwargs):
        return f"正在获取结构基本信息: {kwargs['args'].get('structure_path')}"
    
    def outputShow(self, kwargs):
        return kwargs["stdout"], []

    def summary(self, kwargs):
        report = "stdout: " + kwargs["stdout"] + "\n" + "stderr: " + kwargs["stderr"] + "\n"
        return f"结构基本信息获取完成。获取情况: {report}。请基于此信息进行后续判断。"


class stru_basic_detail(Tool, calltype="python"):
    """
    读取结构文件并输出完整结构信息（包括晶格、原子坐标等）的L1工具。
    该工具仅忠实读取文件内容并转化为结构化数据，不进行额外的结构类型识别或物理性质分析。当AI需要获取结构的具体坐标、晶格常数等详细数值信息以进行自主分析时，应调用此工具。
    
    Args:
        structure_path (str): [PATH_REQUIRED] 必需。 结构文件路径。支持 cif, poscar, stru, xyz 等常见格式。
    """
    DESCRIPTION = "读取结构文件并输出完整结构细节，包括晶格、坐标、真空与对称性等信息。"
    DISPLAY_NAME = "结构文件读取工具"
    CONDA_ENV = 'abacus-env'
    SIF = "abacus:1.0.5"
    LEVEL = 1
    CPU = 1

    def call(self, kwargs):
        cwd = os.getcwd()
        structure_path = kwargs['args'].get('structure_path')
        # brief_mode 已被移除，默认强制输出完整坐标
        
        if not structure_path:
            raise ValueError("'structure_path' is required.")
        
        structure_abs, path_notices = _resolve_structure_input_path(structure_path)
        for _msg in path_notices:
            print(f"Notice: {_msg}")

        if not structure_abs.exists():
            raise FileNotFoundError(f"Structure file not found: {structure_abs}")
            
        try:
            # check_info=True 以获取基础结构信息 (如 formula, pbc 等)，
            # 但不进行复杂的物理分析 (由 L2 工具负责)
            atoms, stru_info = read_structure(str(structure_abs), check_info=True)
            
            if atoms is None:
                raise ValueError(f"Failed to read structure from {structure_abs}")
            
            # 1. 获取详细的坐标信息 (return_coords=True)
            details = get_atoms_detail(atoms, return_coords=True)
            
            # 2. 将 stru_info 中的关键识别信息合并到 details 中
            # 避免 redundant: formula, atom_count, species_counts 等已在 details 或其推导中
            # 需要补充: stru_type, vacuum_info, symmetry_info
            
            if stru_info:
                # 补充结构类型
                details["stru_type"] = stru_info.get("stru_type", "unknown")
                
                # 补充真空层信息 (仅当存在真空层时)
                if stru_info.get("vacuum_axis_indices"):
                    details["vacuum_info"] = {
                        "axes": stru_info.get("vacuum_axis_indices"),
                        "thickness": stru_info.get("vac_thickness_map")
                    }
                
                # 补充对称性信息 (仅当识别成功时)
                sym = stru_info.get("symmetry_info", {})
                if sym.get("spacegroup_number"):
                    details["symmetry"] = {
                        "number": sym.get("spacegroup_number"),
                        "symbol": sym.get("spacegroup_symbol"),
                        "crystal_system": sym.get("crystal_system")
                    }
            print("结构详细信息：\n")
            print(json.dumps(details, indent=4, ensure_ascii=False))

        except Exception as e:
            raise RuntimeError(f"Error reading structure from {structure_abs.name}: {e}")

    def inputShow(self, **kwargs):
        return f"正在获取结构详细信息: {kwargs['args'].get('structure_path')}"
    
    def outputShow(self, kwargs):
        return kwargs["stdout"], []

    def summary(self, kwargs):
        # Provide a summary for the LLM
        report = "stdout: " + kwargs["stdout"] + "\n" + "stderr: " + kwargs["stderr"] + "\n"
        return f"结构详细信息获取完成。获取报告: {report}。请你理解结构文件信息及其含义，并根据需要进行后续分析。"



class stru_basic_selector(Tool, calltype="python"):
    """
    结构原子选择工具。该工具提供灵活的原子筛选功能，支持按元素类型、空间坐标范围、以及原子层数进行筛选。
    支持四种模式（select_mode）：
    1. "none" (默认)：仅按元素筛选（若指定了 element）。若 element 未指定，则选择所有原子。
    2. "index": 进一步按指定索引筛选原子。需要提供 indices。
    3. "range"：进一步按坐标范围（分数或笛卡尔）筛选。需要提供 range_config。
    4. "layer"：进一步按特定方向的原子层筛选，主要用于表面结构沿真空层方向区别层数。需要提供 layer_config。

    Args:
        structure_path (str): [PATH_REQUIRED] 必需。结构文件路径。
        element (str | List[str], optional): 元素过滤条件。可为单个元素、元素列表，或 "all"。
        select_mode (Literal["none", "index", "range", "layer"], optional): 进一步筛选模式。
        indices (int | List[int] | List[List[int]], optional): 仅在 select_mode="index" 时有效。
            - index_scope="element" 时，表示元素内部相对编号（从 1 开始）。
            - index_scope="global" 时，表示结构中的全局原子编号（从 1 开始）。
        index_scope (str, optional): "auto" / "element" / "global"，默认 "auto"。
            - "element": 强制按元素内部编号解释。
            - "global": 强制按全局原子编号解释。
            - "auto": 优先按元素内部编号解释；若超出元素内部数量但全局编号合法且元素匹配，则自动回退为全局编号。
        range_config (dict, optional): 坐标范围筛选配置。
        layer_config (dict, optional): 层数筛选配置。
        inverse (bool, optional): 是否反转最终选择结果。默认为 False。
        output_filename (str, optional): 输出文件名，默认为 "atom_selection.json"。
    """
    DESCRIPTION = "按元素、索引、坐标范围或层数选择结构中的原子，并导出选择结果。支持相对索引/全局索引。"
    DISPLAY_NAME = "结构原子选择工具"
    CONDA_ENV = 'abacus-env'
    SIF = "abacus:1.0.5"
    LEVEL = 1
    CPU = 1

    @staticmethod
    def _parse_indices_arg(indices):
        """Accept int / list / JSON string / comma-separated string and normalize recursively."""
        if isinstance(indices, int):
            return indices
        if isinstance(indices, list):
            return [stru_basic_selector._parse_indices_arg(x) for x in indices]
        if isinstance(indices, str):
            s = indices.strip()
            if not s:
                return []
            # pure integer string
            if re.fullmatch(r"[-+]?\d+", s):
                return int(s)
            # try JSON first: "[3,4]", "[[3,4]]"
            try:
                parsed = json.loads(s)
                return stru_basic_selector._parse_indices_arg(parsed)
            except Exception:
                pass
            # fallback: comma / whitespace separated integers, e.g. "3,4" or "3 4"
            parts = [x for x in re.split(r"[;,\s]+", s) if x]
            if not parts:
                return []
            out = []
            for x in parts:
                if not re.fullmatch(r"[-+]?\d+", x):
                    raise ValueError(f"无法解析 indices 字符串: {indices}")
                out.append(int(x))
            return out if len(out) > 1 else out[0]
        raise ValueError(f"Invalid type for 'indices': {type(indices)}")

    @staticmethod
    def _normalize_index_payload(element, indices):
        """Normalize element / indices into aligned lists for unified processing."""
        indices = stru_basic_selector._parse_indices_arg(indices)
        if isinstance(element, str):
            if isinstance(indices, list) and indices and isinstance(indices[0], list):
                if len(indices) != 1:
                    raise ValueError("当 'element' 为单个字符串时，'indices' 不能是多层嵌套列表；请使用 [1, 2] 或 [[1, 2]]。")
                indices = indices[0]
            if not isinstance(indices, list):
                indices = [indices]
            return [element], [indices]

        if isinstance(element, list):
            if not isinstance(indices, list):
                raise ValueError("当 'element' 为列表时，'indices' 必须是与之对应的 List[List[int]]。")

            # 兼容 element 只有一个元素但 indices 写成 [1,2]
            if len(element) == 1 and (not indices or not isinstance(indices[0], list)):
                return element, [indices if isinstance(indices, list) else [indices]]

            if indices and not isinstance(indices[0], list):
                raise ValueError("当 'element' 为列表时，'indices' 必须是 List[List[int]]，例如 [[1], [2,3]]。")
            if len(element) != len(indices):
                raise ValueError(f"Length mismatch: 'element' has {len(element)} items, but 'indices' has {len(indices)} items.")
            return element, indices

        raise ValueError(f"Invalid type for 'element': {type(element)}")

    @staticmethod
    def _flatten_indices(indices):
        """Flatten int / List[int] / List[List[int]] / string forms to a flat List[int]."""
        indices = stru_basic_selector._parse_indices_arg(indices)
        if isinstance(indices, int):
            return [indices]
        if not isinstance(indices, list):
            raise ValueError(f"Invalid type for 'indices': {type(indices)}")
        flat = []
        for item in indices:
            if isinstance(item, list):
                flat.extend(stru_basic_selector._flatten_indices(item))
            else:
                if not isinstance(item, int):
                    raise ValueError(f"Index must be integer, got {item}")
                flat.append(item)
        return flat

    def call(self, kwargs):
        cwd = os.getcwd()
        args = kwargs['args']
        structure_path = args.get('structure_path')
        element = args.get('element')
        indices = args.get('indices', [])
        index_scope = str(args.get('index_scope', 'auto')).lower()
        if index_scope not in {'auto', 'element', 'global'}:
            raise ValueError("'index_scope' must be one of: 'auto', 'element', 'global'.")
        select_mode = args.get('select_mode', 'none').lower()
        range_config = args.get('range_config', {})
        layer_config = args.get('layer_config', {})
        inverse = args.get('inverse', False)
        output_filename = args.get('output_filename', 'atom_selection.json')

        if not structure_path:
            raise ValueError("'structure_path' is required.")

        structure_abs = Path(structure_path).absolute()
        if not structure_abs.exists():
            raise FileNotFoundError(f"Structure file not found: {structure_abs}")

        try:
            atoms, stru_info = read_structure(str(structure_abs), check_info=False)
            if atoms is None:
                raise ValueError(f"Failed to read structure from {structure_abs}")

            symbols = atoms.get_chemical_symbols()
            total_atoms = len(symbols)
            all_indices = set(range(1, total_atoms + 1))
            current_indices = all_indices.copy()

            # Step 1: optional element prefilter
            target_elements = set()
            if element:
                if isinstance(element, str):
                    if element.lower() == 'all':
                        target_elements = None
                    else:
                        target_elements.add(element)
                elif isinstance(element, list):
                    target_elements.update(element)
                else:
                    raise ValueError(f"Invalid type for 'element': {type(element)}")

            if target_elements:
                element_global_indices = {i + 1 for i, sym in enumerate(symbols) if sym in target_elements}
                if not element_global_indices:
                    raise ValueError(f"No atoms of elements {target_elements} found in structure.")
                current_indices &= element_global_indices

            # Step 2: mode-specific filtering
            if select_mode == 'index':
                if not indices:
                    raise ValueError("Argument 'indices' is required when select_mode='index'.")

                notices = []
                selected_indices_from_list = set()

                # Case A: no explicit element restriction or element="all" -> pure global indexing
                if element is None or (isinstance(element, str) and element.lower() == 'all'):
                    if index_scope == 'element':
                        raise ValueError("当 'element' 未指定或为 'all' 时，不能使用 index_scope='element'。请改用 'global' 或 'auto'。")
                    flat_indices = self._flatten_indices(indices)
                    for idx in flat_indices:
                        if not isinstance(idx, int):
                            raise ValueError(f"Global index must be integer, got {idx}")
                        if idx < 1 or idx > total_atoms:
                            raise ValueError(f"Global index {idx} out of range (found {total_atoms} atoms)")
                        selected_indices_from_list.add(idx)
                    current_indices = selected_indices_from_list
                else:
                    # Case B: explicit element restriction
                    elements_to_process, indices_to_process = self._normalize_index_payload(element, indices)

                    for specific_element, specific_indices in zip(elements_to_process, indices_to_process):
                        element_global_indices_list = [i + 1 for i, sym in enumerate(symbols) if sym == specific_element]
                        if not element_global_indices_list:
                            raise ValueError(f"No atoms of element {specific_element} found.")

                        num_element_atoms = len(element_global_indices_list)

                        for idx in specific_indices:
                            if not isinstance(idx, int):
                                raise ValueError(f"Index must be integer, got {idx} in indices for {specific_element}")

                            mode_used = None
                            global_idx = None

                            if index_scope == 'global':
                                mode_used = 'global'
                            elif index_scope == 'element':
                                mode_used = 'element'
                            else:  # auto
                                if 1 <= idx <= num_element_atoms:
                                    mode_used = 'element'
                                elif 1 <= idx <= total_atoms and symbols[idx - 1] == specific_element:
                                    mode_used = 'global'
                                    notices.append(
                                        f"索引 {idx} 对元素 {specific_element} 已自动按全局编号解释（该元素仅有 {num_element_atoms} 个原子）。"
                                    )
                                elif 1 <= idx <= total_atoms and symbols[idx - 1] != specific_element:
                                    actual_element = symbols[idx - 1]
                                    raise ValueError(
                                        f"Index {idx} 超出元素 {specific_element} 的相对编号范围 (1..{num_element_atoms})；"
                                        f"同时其作为全局编号对应元素 {actual_element}，与请求元素不匹配。"
                                        f"若想按元素内部编号选择，请改成 1..{num_element_atoms}；若想按全局编号选择，请确认元素或设置 index_scope='global'。"
                                    )
                                else:
                                    raise ValueError(
                                        f"Index {idx} is out of range for both element {specific_element} (1..{num_element_atoms}) and global atoms (1..{total_atoms})"
                                    )

                            if mode_used == 'global':
                                if idx < 1 or idx > total_atoms:
                                    raise ValueError(f"Global index {idx} out of range (found {total_atoms} atoms)")
                                global_idx = idx
                                actual_element = symbols[global_idx - 1]
                                if actual_element != specific_element:
                                    raise ValueError(
                                        f"Global index {idx} corresponds to element {actual_element}, not requested element {specific_element}"
                                    )
                            else:
                                if idx < 1 or idx > num_element_atoms:
                                    raise ValueError(
                                        f"Relative index {idx} out of range for element {specific_element} (found {num_element_atoms} atoms). "
                                        f"如果你想按结构全局编号选择，请传入 index_scope='global'。"
                                    )
                                global_idx = element_global_indices_list[idx - 1]

                            selected_indices_from_list.add(global_idx)

                    current_indices = selected_indices_from_list
                    for msg in notices:
                        print(f"Notice: {msg}")

            elif select_mode == 'range':
                if not range_config:
                    raise ValueError("range_config is required when select_mode='range'")

                coord_type = range_config.get('type', 'fractional').lower()
                if coord_type == 'fractional':
                    coords = atoms.get_scaled_positions()
                elif coord_type == 'cartesian':
                    coords = atoms.get_positions()
                else:
                    raise ValueError(f"Unknown coordinate type: {coord_type}")

                axis_map = {'A': 0, 'B': 1, 'C': 2, 'X': 0, 'Y': 1, 'Z': 2, '0': 0, '1': 1, '2': 2}
                indices_to_remove = set()
                for idx in current_indices:
                    atom_idx = idx - 1
                    pos = coords[atom_idx]
                    keep = True
                    for key, val in range_config.items():
                        if key == 'type':
                            continue
                        axis = axis_map.get(str(key).upper())
                        if axis is None:
                            continue
                        min_val, max_val = val
                        if not (min_val <= pos[axis] <= max_val):
                            keep = False
                            break
                    if not keep:
                        indices_to_remove.add(idx)
                current_indices -= indices_to_remove

            elif select_mode == 'layer':
                if not layer_config:
                    raise ValueError("layer_config is required when select_mode='layer'")

                direction_key = layer_config.get('direction')
                if not direction_key:
                    raise ValueError("layer_config must specify 'direction'")

                num_layers = int(layer_config.get('num_layers', 1))
                side = layer_config.get('side', 'top').lower()
                tolerance = float(layer_config.get('tolerance', 0.04))
                frac_coords = atoms.get_scaled_positions()
                axis_map = {'A': 0, 'B': 1, 'C': 2, 'X': 0, 'Y': 1, 'Z': 2, '0': 0, '1': 1, '2': 2}
                axis = axis_map.get(str(direction_key).upper())
                if axis is None:
                    raise ValueError(f"Invalid direction: {direction_key}")

                all_coords_along_axis = frac_coords[:, axis]
                sorted_coords = np.sort(np.unique(all_coords_along_axis))
                layers = []
                if len(sorted_coords) > 0:
                    current_layer = [sorted_coords[0]]
                    for c in sorted_coords[1:]:
                        if c - current_layer[0] <= tolerance:
                            current_layer.append(c)
                        else:
                            layers.append(np.mean(current_layer))
                            current_layer = [c]
                    layers.append(np.mean(current_layer))

                if num_layers > len(layers):
                    target_layer_centers = set(layers)
                else:
                    if side == 'top':
                        target_layer_centers = set(layers[-num_layers:])
                    elif side == 'bottom':
                        target_layer_centers = set(layers[:num_layers])
                    else:
                        raise ValueError(f"Unknown side: {side}. Must be 'top' or 'bottom'.")

                indices_to_keep = set()
                for idx in current_indices:
                    atom_idx = idx - 1
                    pos = frac_coords[atom_idx, axis]
                    for center in target_layer_centers:
                        if abs(pos - center) <= tolerance:
                            indices_to_keep.add(idx)
                            break
                current_indices = indices_to_keep

            elif select_mode != 'none':
                raise ValueError(f"Unknown select_mode: {select_mode}")

            if inverse:
                current_indices = all_indices - current_indices

            final_list = sorted(list(current_indices))
            if not final_list:
                print("Warning: No atoms selected based on the provided criteria.")

            output_data = {
                "selected_atoms": final_list,
                "source_structure": str(structure_path),
                "description": (
                    f"Selection from {os.path.basename(structure_path)}. Mode: {select_mode}, "
                    f"Element: {element}, Indices: {indices}, IndexScope: {index_scope}, "
                    f"Range: {range_config}, Layer: {layer_config}, Inverse: {inverse}"
                )
            }

            output_path = os.path.join(cwd, output_filename)
            with open(output_path, 'w') as f:
                json.dump(output_data, f, indent=4)

            print("原子筛选完成。")
            print(f"模式: {select_mode}")
            print(f"索引解释方式: {index_scope}")
            print(f"已选原子数量: {len(final_list)}")
            print(f"结果已保存至: {output_path}")

            register_path(self, kwargs, 'atom_selection_file', output_path)
            kwargs['tool_data'] = {'selection_file': output_path}

        except Exception as e:
            raise RuntimeError(f"Error selecting atoms from {structure_abs.name}: {e}")

    def inputShow(self, **kwargs):
        return f"正在从结构中选择原子: {kwargs['args']}"

    def outputShow(self, kwargs):
        files = [kwargs['tool_data'].get('selection_file')] if kwargs.get('tool_data') else []
        return kwargs["stdout"], files

    def summary(self, kwargs):
        report = "stdout: " + kwargs["stdout"] + "\n" + "stderr: " + kwargs["stderr"] + "\n"
        return f"原子筛选完成。获取报告：{report}。请将原子筛选文件路径传递给下游工具。"
