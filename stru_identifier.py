from adam_community.tool import Tool
import os
import json
from pathlib import Path
from utils.path_registry import register_path
from ase.io import write
import numpy as np
import dpdata
from ase.constraints import FixAtoms
from ase.data import covalent_radii
from utils.stru_read import ensure_3d_pbc
from utils.stru_read import read_structure, print_structure_info, get_structure_info
import utils.abacus_rules as rules
from utils.stru_operations import swap_crystal_lattice
from utils.env_setting import get_abacus_pporb_paths, match_abacus_pp_orb

class stru_worker_identifier(Tool, calltype="python"):
    """
    结构识别 L2 工具：在准备 ABACUS 计算输入前对结构进行识别与风险提示。当且仅当结构建模完成，准备进行 ABACUS 计算之前，才使用此工具。

    Args:
        structure_path (str): [PATH_REQUIRED] 必需。 结构文件路径（cif、POSCAR、STRU 等）。
        vacuum_detect_thr (float, optional): 可选。真空层识别阈值(Å)，默认 6.0。
        vaccum_min_thr (float, optional): 可选。真空层最小建议阈值(Å)，默认 10.0；不足则提示 Warning。
        cubic_min_length (float, optional): 可选。识别 cubic_cluster 的立方边长阈值(Å)，默认 9.8。
        symprec_decimal (int, optional): 可选。立方判定与对称分析使用的小数精度，默认 2。
        min_distance_warn_threshold (float, optional): 可选。最小原子间距告警阈值(Å)，默认 1.0。
        mic_mode (int, optional): 可选。最短镜像约束模式，0 自动(依据 PBC)、1 开启、2 关闭，默认 0。
        radii_warn_factor (float, optional): 可选。与元素共价半径和相比的紧密程度告警因子，默认 0.6。

    Raises:
        FileNotFoundError: 结构文件不存在。
        RuntimeError: 结构读取失败或识别过程中发生错误。
    """
    DISPLAY_NAME = "结构识别工具"
    CONDA_ENV = 'abacus-env'
    NETWORK = False
    collection_name = "ASE"
    LEVEL = 2  # as a mark
    PARTITION = "cpu"
    CPU = 2
    SIF = "abacus:1.0.5"

    def call(self, kwargs):
        cwd = os.getcwd()
        
        structure_path = kwargs['args'].get('structure_path')
        vacuum_detect_thr = kwargs['args'].get('vacuum_detect_thr', 6.0)
        vaccum_min_thr = kwargs['args'].get('vaccum_min_thr', 10.0)
        cubic_min_length = kwargs['args'].get('cubic_min_length', 9.8)
        symprec_decimal = kwargs['args'].get('symprec_decimal', 2)
        min_distance_warn_threshold = kwargs['args'].get('min_distance_warn_threshold', 0.9)
        mic_mode = kwargs['args'].get('mic_mode', 0)
        radii_warn_factor = float(kwargs['args'].get('radii_warn_factor', 0.7))
        
        # 预定义赝势轨道环境变量, 用于写入 ABACUS/STRU 格式
        pp_path, orb_path = get_abacus_pporb_paths()
        os.environ['ABACUS_PP_PATH'] = pp_path
        os.environ['ABACUS_ORB_PATH'] = orb_path

        # 读取结构文件并做存在性与格式容错
        if not structure_path or not os.path.exists(structure_path):
            raise FileNotFoundError(f"结构文件不存在: {structure_path}")
        
        # 1. 读取结构与基础识别
        structure_abs = str(Path(structure_path).absolute())
        atoms, stru_info = read_structure(
            structure_abs, 
            check_info=True,
            vacuum_detect_thr=vacuum_detect_thr,
            cubic_min_length=cubic_min_length,
            symprec_decimal=symprec_decimal
        )
        

        # 2. PBC 检查与修复
        pbc_info = stru_info.get("pbc_info", [True, True, True])
        pbc_fixed = False
        if not all(pbc_info):
            print("Warning: ABACUS不支持非三维周期性计算 (PBC: {pbc_info})。")
            try:
                atoms = ensure_3d_pbc(atoms, vacuum=vaccum_min_thr)
                print("Notice: 非PBC结构已自动包裹进带真空的三维晶胞并开启PBC，以适配ABACUS计算需求。")
                pbc_fixed = True
            except Exception as e:
                raise ValueError(f"非三维PBC结构处理失败：{e}")

        # 若PBC修复过，需刷新结构信息
        if pbc_fixed:
             stru_info = get_structure_info(
                atoms,
                vacuum_detect_thr=vacuum_detect_thr,
                cubic_min_length=cubic_min_length,
                symprec_decimal=symprec_decimal
            )
             # Update pbc_info for later use
             pbc_info = stru_info.get("pbc_info", [True, True, True])

        # 3. 自动晶格轴变换 (Auto Lattice Swap)
        stru_type = stru_info.get("stru_type", "unknown")
        is_swapped = False
        swap_log = ""
        
        if stru_type == "layer":
            layer_info = stru_info.get("layer_info", {})
            long_axis = layer_info.get("long_axis")
            if long_axis is not None and long_axis != 2:
                print(f"Notice: 检测到二维材料面内长轴为 {long_axis} (0:A, 1:B, 2:C)，正在进行晶格变换将其调整至C轴以优化并行效率...")
                swap_indices = [long_axis, 2]
                atoms = swap_crystal_lattice(atoms, swap_indices)
                is_swapped = True
                swap_log = f"已将面内长轴从 {long_axis} 交换至 2 (C轴)。"

        elif stru_type == "string":
            string_info = stru_info.get("string_info", {})
            ext_axis = string_info.get("extension_axis")
            if ext_axis is not None and ext_axis != 2:
                print(f"Notice: 检测到一维材料延伸轴为 {ext_axis} (0:A, 1:B, 2:C)，正在进行晶格变换将其调整至C轴以优化并行效率...")
                swap_indices = [ext_axis, 2]
                atoms = swap_crystal_lattice(atoms, swap_indices)
                is_swapped = True
                swap_log = f"已将延伸轴从 {ext_axis} 交换至 2 (C轴)。"
        
        if is_swapped:
            print(swap_log)
            # 晶格变换后，再次刷新结构信息
            stru_info = get_structure_info(
                atoms,
                vacuum_detect_thr=vacuum_detect_thr,
                cubic_min_length=cubic_min_length,
                symprec_decimal=symprec_decimal
            )
            
        # 最终结构信息展示
        print_structure_info(stru_info)

        # 4. 结构转换与保存 (Standardization)
        base_noext = os.path.splitext(structure_abs)[0]
        converted_structure_abs = base_noext + "_checked.stru"
        
        # 自动匹配赝势与轨道，解决 ASE 默认映射缺失问题 (如 Ce)
        elements = list(set(atoms.get_chemical_symbols()))
        pp_dict, orb_dict = match_abacus_pp_orb(elements, pp_path, orb_path)
        
        print(f"Notice: 正在将结构保存为 ABACUS/STRU 格式: {os.path.relpath(converted_structure_abs, cwd)}")
        try:
            write(converted_structure_abs, atoms, format='abacus', pp=pp_dict, basis=orb_dict)
            print(f"Success: 结构已成功保存为 ABACUS/STRU 格式: {os.path.relpath(converted_structure_abs, cwd)}")
        except Exception as e:
            # 尝试使用 dpdata 进行补救
            dpdata_success = False
            try:
                
                # Convert ASE atoms to dpdata System
                system = dpdata.System(atoms, fmt='ase/structure')
                
                # 准备 dpdata 需要的参数
                # 1. 磁矩 (mag)
                mag = None
                if atoms.has('initial_magmoms'):
                    mag = atoms.get_initial_magnetic_moments().tolist()
                
                # 2. 约束 (move): dpdata 需要 [[1,1,1], [0,0,0], ...] 格式，1表示移动，0表示固定
                # 默认为全部可动
                move = np.ones((len(atoms), 3), dtype=int)
                for constr in atoms.constraints:
                    if isinstance(constr, FixAtoms):
                        # FixAtoms 使用索引列表
                        for idx in constr.index:
                            move[idx] = [0, 0, 0]
                move_list = move.tolist()

                # 3. 赝势和轨道 (pp_file, numerical_orbital)
                # 注意：dpdata 参数名是 pp_file 和 numerical_orbital
                # 传入字典 {Element: Filename} 即可

                system.to('abacus/stru', converted_structure_abs, 
                          pp_file=pp_dict, 
                          numerical_orbital=orb_dict,
                          mag=mag,
                          move=move_list)
                
                print(f"Success: 使用 dpdata 成功转化为 STRU 格式: {os.path.relpath(converted_structure_abs, cwd)}")
                dpdata_success = True
            except Exception as dp_e:
                print(f"Warning: dpdata 转化 ABACUS/STRU 格式失败: {dp_e}")

            if not dpdata_success:
                try:
                    converted_structure_abs = base_noext + "_checked.vasp"
                    write(converted_structure_abs, atoms)
                    print(f"结构转化降级为 POSCAR 格式: {os.path.relpath(converted_structure_abs, cwd)}")
                except Exception as e2:
                    print(f"Error: 结构转化完全失败: {e2}")
                    converted_structure_abs = None

        # 5. 几何风险检查 (Vacuum, Distance)
        report_lines = []
        
        # 5.1 真空层检查
        vac_thickness_map = stru_info.get("vac_thickness_map", {})
        if vac_thickness_map:
            for ax, th in vac_thickness_map.items():
                if th < vaccum_min_thr:
                    report_lines.append(f"Warning: {['A', 'B', 'C'][ax]}方向真空层不足({th:.2f} Å)，建议≥ {vaccum_min_thr} Å")
        
        # 5.2 PBC 检查已在前面完成
        # ...
        
        # 5.3 原子间距检查
        self._check_atomic_distances(
            atoms, 
            report_lines, 
            mic_mode, 
            pbc_info, 
            min_distance_warn_threshold, 
            radii_warn_factor
        )

        # 4. 领域规则分析与参数建议 (调用 Rules 模块)
        input_suggestion, rule_reports = rules.get_input_suggestion(
            atom_count=stru_info.get("atom_count", len(atoms)),
            species_counts=stru_info.get("species_counts", {}),
            stru_type=stru_info.get("stru_type", "unknown"),
            vacuum_axis_indices=stru_info.get("vacuum_axis_indices", []),
            layer_info=stru_info.get("layer_info"),
            string_info=stru_info.get("string_info"),
            pbc_info=pbc_info
        )
        report_lines.extend(rule_reports)

        # 5. 输出报告
        print("\n" + "\n".join(report_lines))
        
        # 6. 保存建议与结果
        suggestion_file_abs = base_noext + "_inputs_suggest.json"
        try:
            with open(suggestion_file_abs, 'w') as f:
                json.dump(input_suggestion, f, indent=2)
            print(f"根据结构特征建议了一些输入参数，输入参数建议文件: {os.path.relpath(suggestion_file_abs, cwd)}")
        except Exception as e:
            print(f"Warning: 基于结构特征建议的输入参数文件保存失败: {e}")
            suggestion_file_abs = None

        suggestion_file_rel = os.path.relpath(suggestion_file_abs, cwd)
        converted_structure_rel = os.path.relpath(converted_structure_abs, cwd)
        
        kwargs['tool_data'] = {
            'suggestion_file': suggestion_file_rel,
            'converted_structure_path': converted_structure_rel,
        }
        
        # 登记路径
        register_path(self, kwargs, 'inputs_dir', structure_path)
        register_path(self, kwargs, 'work_dir', converted_structure_rel)
        register_path(self, kwargs, 'outputs_dir', suggestion_file_rel)

    def _check_atomic_distances(self, atoms, report_lines, mic_mode, pbc_info, min_thr, radii_factor):
        """辅助方法：检查原子间距"""
        try:
            atoms_centered = atoms.copy()
            atoms_centered.center()
            atom_count = len(atoms)
            mic_flag = True if mic_mode == 1 else False if mic_mode == 2 else any(pbc_info)
            
            if atom_count == 1:
                # 单原子自镜像检查
                cell = atoms_centered.get_cell()
                v0, v1, v2 = cell[0], cell[1], cell[2]
                min_dist = float('inf')
                for a in (-1, 0, 1):
                    for b in (-1, 0, 1):
                        for c in (-1, 0, 1):
                            if a == 0 and b == 0 and c == 0: continue
                            d = float(np.linalg.norm(a * v0 + b * v1 + c * v2))
                            if d < min_dist: min_dist = d
                report_lines.append(f"最小原子间距: {min_dist:.3f} Å")
                if not np.isnan(min_dist) and min_dist < float(min_thr):
                    report_lines.append("Warning: 原子间距过短")
            else:
                dists = atoms_centered.get_all_distances(mic=mic_flag)
                for i in range(atom_count):
                    dists[i, i] = np.inf
                min_dist = float(np.min(dists))
                report_lines.append(f"最小原子间距: {min_dist:.3f} Å")
                if not np.isnan(min_dist) and min_dist < float(min_thr):
                    report_lines.append("Warning: 原子间距过短")
                
                # 统计过短原子间距
                symbols = atoms_centered.get_chemical_symbols()
                zs = atoms_centered.get_atomic_numbers()
                
                # 仅在发现异常距离时收集详细信息，避免对大体系进行完全遍历
                # 快速检查：是否有任何距离小于最大可能阈值（假设最大共价半径约为2.5A, 2.5*2*0.7 ~ 3.5A）
                # min_dist 已经在上面计算过
                max_possible_threshold = 4.0 
                if min_dist > max_possible_threshold:
                        report_lines.append("Notice: 未发现显著偏小原子间距，结构合理。")
                else:
                    short_pairs = []
                    # 仅保留距离显著偏小（过近）的原子对
                    for i in range(atom_count):
                        for j in range(i+1, atom_count):
                            dij = float(dists[i, j])
                            # 预筛选：如果距离大于阈值上限，直接跳过半径计算
                            if dij > max_possible_threshold:
                                continue
                                
                            rsum = float(covalent_radii[zs[i]] + covalent_radii[zs[j]])
                            # 判断标准：距离小于阈值 OR 距离小于共价半径和的一定比例
                            if dij < max(float(min_thr), float(radii_factor) * rsum):
                                si, sj = symbols[i], symbols[j]
                                short_pairs.append((dij, i, j, si, sj))
                    
                    if short_pairs:
                        short_pairs.sort(key=lambda x: x[0])
                        viol_count = len(short_pairs)
                        report_lines.append(f"Warning: 发现{viol_count}对原子间距显著偏小 (可能过近):")
                        
                        # 输出所有过近原子对 (不再截断)
                        # 为了防止极端情况下的日志刷屏，可以设置一个较大的内部安全上限 (例如 50)
                        safe_limit = 50
                        
                        for k in range(min(viol_count, safe_limit)):
                            dij, i, j, si, sj = short_pairs[k]
                            report_lines.append(f"  {si}-{sj}({i},{j}): {dij:.3f} Å")
                        
                        if viol_count > safe_limit:
                            report_lines.append(f"  ...等共{viol_count}对 (显示前{safe_limit}对)")
                    else:
                        report_lines.append("Notice: 未发现显著偏小原子间距，结构合理。")
                            
        except Exception as e:
            report_lines.append(f"Warning: 原子间距检查失败: {e}")

    def inputShow(self, **kwargs):
        return f"对待计算结构进行结构识别。该识别在结构建模完成、准备ABACUS输入之前触发。"

    def outputShow(self, kwargs):
        files = [kwargs['tool_data']['suggestion_file'], kwargs['tool_data']['converted_structure_path']]
        return f"{kwargs['stdout']}", files

    def summary(self, kwargs):
        report = "stdout: " + kwargs["stdout"] + "\n" + "stderr: " + kwargs["stderr"] + "\n"
        suggestion_file = kwargs.get('tool_data', {}).get('suggestion_file')
        suggestion_json_str = ""
        
        if suggestion_file and os.path.exists(suggestion_file):
            try:
                with open(suggestion_file, 'r') as f:
                    suggestion_json_str = json.dumps(json.load(f), ensure_ascii=False)
            except Exception:
                suggestion_json_str = ""
                
        summary_info = f"结构识别任务报告：{report}，结构特征及建议输入参数：{suggestion_json_str if suggestion_json_str else '未提供或读取失败'}，你需要根据上述结构识别结果和建议输入参数，以层次清晰的markdown总结结构识别报告，该报告需囊括所识别结构的各个特点，根据结构特征和建议输入参数，再次对当前任务进行可行性分析，并给出后续工具调用建议，完善任务列表，与用户进行对话沟通下一步细节！"
                
        return summary_info
