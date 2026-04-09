import math

# 周期元素集合用于快速特征与风险提示（如重元素、d 区元素等）
PERIOD_1 = {"H", "He"}
PERIOD_2 = {"Li", "Be", "B", "C", "N", "O", "F", "Ne"}
PERIOD_3 = {"Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar"}
PERIOD_4 = {"K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr"}
PERIOD_5 = {"Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe"}
PERIOD_6 = {"Cs", "Ba", "La", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi"} # other period_6 elements do not support

D_BLOCK_ELEMENTS = {
    'Sc','Ti','V','Cr','Mn','Fe','Co','Ni','Cu','Zn',
    'Y','Zr','Nb','Mo','Tc','Ru','Rh','Pd','Ag','Cd',
    'Hf','Ta','W','Re','Os','Ir','Pt','Au','Hg'
}
SPIN_REQUIRED_D_ELEMENTS = {
    'Co', 'Cr', 'Cu', 'Fe', 'Mn', 'Mo', 'Ni', 'Os', 'Ru', 'V', 'W'
}
FERRO_MAGNETIC_ELEMENTS = {'V', 'Cr', 'Mn', 'Co', 'Fe', 'Ni'}
LANTHANIDE_ELEMENTS = {'Ce','Pr','Nd','Pm','Sm','Eu','Gd','Tb','Dy','Ho','Er','Tm','Yb','Lu'}  # La本身不在里面
ACTINIDE_ELEMENTS = {'Ac','Th','Pa','U','Np','Pu','Am','Cm','Bk','Cf','Es','Fm','Md','No','Lr'}
HEAVY_ELEMENTS = set().union(
    PERIOD_5, PERIOD_6, LANTHANIDE_ELEMENTS, ACTINIDE_ELEMENTS
)

SUPPORTED_ELEMENTS = set().union(
    PERIOD_1, PERIOD_2, PERIOD_3, PERIOD_4, PERIOD_5, PERIOD_6, LANTHANIDE_ELEMENTS
)

# 元素分类集合
METALS = set().union(
    {"Li", "Be", "Na", "Mg", "Al", "K", "Ca"},
    D_BLOCK_ELEMENTS,
    PERIOD_5, PERIOD_6, LANTHANIDE_ELEMENTS, ACTINIDE_ELEMENTS
) - {"H", "He", "B", "C", "N", "O", "F", "Ne", "Si", "P", "S", "Cl", "Ar", "Ge", "As", "Se", "Br", "Kr", "Te", "I", "Xe", "At", "Rn"}

SEMICONDUCTORS_IV = {"Si", "Ge"}
SEMICONDUCTORS_III_V_A = {"Al", "Ga", "In"}
SEMICONDUCTORS_III_V_B = {"N", "P", "As", "Sb"}
SEMICONDUCTORS_II_VI_A = {"Zn", "Cd", "Hg"}
SEMICONDUCTORS_II_VI_B = {"O", "S", "Se", "Te"}

NON_METALS = {"H", "C", "N", "O", "F", "P", "S", "Cl", "Se", "Br", "I"}

# 结构规模定义
MEGA_ATOM_COUNT = 1000
HUGE_ATOM_COUNT = 240
LARGE_ATOM_COUNT = 100
MEDIUM_ATOM_COUNT = 40
SMALL_ATOM_COUNT = 10

def check_unsupported_elements(species_set):
    """检查是否包含不支持的元素"""
    unsupported = species_set - SUPPORTED_ELEMENTS
    if unsupported:
        raise ValueError(f"结构中包含赝势库不支持的元素: {sorted(list(unsupported))}")

def get_input_suggestion(
    atom_count: int,
    species_counts: dict,
    stru_type: str,
    vacuum_axis_indices: list,
    layer_info: dict = None,
    string_info: dict = None,
    pbc_info: list = None
):
    """
    根据结构信息生成 ABACUS 输入参数建议和报告。
    
    Returns:
        tuple: (input_suggestion: dict, report_lines: list)
    """
    report_lines = []
    
    # 基础建议模板
    input_suggestion = {
        "reason_tags": [],
        "nspin": 1,
        "init_magmom_set": {},
        "inputs_para":{
            "mixing_beta": 0.4,
            "mixing_ndim": 8,
            "mixing_gg0": 1.0,
            "smearing_method": "gauss",
            "smearing_sigma": 0.004,
            "force_thr_ev": 0.01,
            "stress_thr": 1.0,
            "gamma_only": 0,
            "symmetry": 1,
            "scf_nmax": 100,
            "scf_thr": 1e-7,
        }
    }

    # 1. 结构规模分析
    if atom_count > MEGA_ATOM_COUNT:
        report_lines.append(f"Warning: 超大型结构({atom_count}原子)的计算消耗非常大且容易内存溢出，难以进行，请谨慎！！")
        input_suggestion["reason_tags"].append("mega_structure")
    elif atom_count > HUGE_ATOM_COUNT:
        report_lines.append(f"Warning: 较大结构({atom_count}原子)需要很多计算消耗，请注意！")
        input_suggestion["reason_tags"].append("huge_structure")
    elif atom_count > LARGE_ATOM_COUNT:
        input_suggestion["reason_tags"].append("large_structure")
        report_lines.append(f"Notice: 大结构({atom_count}原子)计算量较大，建议适度放宽结构优化收敛阈值并合理设置并行。")
    elif atom_count > MEDIUM_ATOM_COUNT:
        input_suggestion["reason_tags"].append("medium_structure")
        report_lines.append(f"Notice: 中等规模结构({atom_count}原子)建议略放宽收敛阈值并关注混合参数稳定性。")
    elif atom_count > SMALL_ATOM_COUNT:
        input_suggestion["reason_tags"].append("small_structure")
        report_lines.append(f"Notice: 小规模结构({atom_count}原子)可以采用较严格的收敛阈值以提升精度。")
    else:
        input_suggestion["reason_tags"].append("tiny_structure")
        report_lines.append(f"Notice: 极小规模结构({atom_count}原子)建议使用严格收敛阈值与较高精度参数。")
    
    if atom_count == 1 and stru_type in ["cluster", "cubic_cluster"]:
        input_suggestion["reason_tags"].append("single_atom")
        report_lines.append(f"Notice: 检测到单原子体系，单原子要算准其电子结构需要设置一系列参数，请注意！")
        
    if stru_type != "bulk":
        input_suggestion["reason_tags"].append("non_bulk")

    # 2. 结构类型与真空层建议
    report_lines.append(f"真空层方向: {vacuum_axis_indices}")
    
    if stru_type == "layer":
        if layer_info:
            li = layer_info
            report_lines.append(f"二维结构详情: 真空轴={li.get('vacuum_axis')}, 面内长轴={li.get('long_axis')}, 面内短轴={li.get('short_axis')} (0:x, 1:y, 2:z)")
            # 晶格变换已在结构识别工具中自动处理，此处仅展示信息
        report_lines.append("Suggestion: 表面体系建议在真空层方向开启偶极校正。")
        
    if stru_type == "string":
        if string_info:
            si = string_info
            report_lines.append(f"一维结构详情: 原子延展轴向={si.get('extension_axis')} (0:x, 1:y, 2:z)")
            # 晶格变换已在结构识别工具中自动处理，此处仅展示信息

    if stru_type in ["cluster", "cubic_cluster"]:
        report_lines.append("Notice: 团簇/分子体系计算时K点参数需设置为Gamma点")

    # 3. 元素类型检查
    species_set = set(species_counts.keys())
    check_unsupported_elements(species_set)

    # 统计元素占比
    total_atoms = sum(species_counts.values())
    composition_ratios = {}
    if total_atoms > 0:
        composition_lines = []
        sorted_species = sorted(species_counts.items(), key=lambda x: x[1], reverse=True)
        for sp, count in sorted_species:
            ratio = count / total_atoms
            composition_ratios[sp] = ratio
            composition_lines.append(f"{sp}: {ratio*100:.1f}%")
        report_lines.append(f"元素占比: {', '.join(composition_lines)}")
        
        # 基于元素占比的材料类型推断
        mat_type, confidence = infer_material_type(composition_ratios)
        if mat_type:
            report_lines.append(f"Notice: 根据元素占比推测该材料可能为【{mat_type}】(置信度: {confidence})。")
            
        # 基于元素占比的特殊体系检测 (Doping, HEA)
        special_sys = detect_special_systems(composition_ratios)
        if special_sys:
            report_lines.extend(special_sys)
    
    non_bulk = "non_bulk" in input_suggestion["reason_tags"]
    has_d_block = bool(species_set & D_BLOCK_ELEMENTS)
    has_spin_required_elements = bool(species_set & SPIN_REQUIRED_D_ELEMENTS)
    has_ferro = bool(species_set & FERRO_MAGNETIC_ELEMENTS)
    has_lanthanides = bool(species_set & LANTHANIDE_ELEMENTS)
    has_heavy_elements = bool(species_set & HEAVY_ELEMENTS)
    has_oxygen = 'O' in species_set
    
    if has_oxygen:
        report_lines.append("Warning: 含氧体系（尤其是O2分子）可能需要开启自旋极化计算，请检查是否需要设置nspin=2。")

    if has_spin_required_elements:
        report_lines.append("Notice: 含有特定过渡金属(Co/Cr/Cu/Fe/Mn/Mo/Ni/Os/Ru/V/W)的体系建议打开自旋极化计算")
        input_suggestion["reason_tags"].append("spin_required_tm")
    elif has_d_block:
         report_lines.append(f"Notice: 含有过渡金属元素{list(species_set & D_BLOCK_ELEMENTS)}，但根据经验可能不需要强制开启自旋极化。")

    if has_ferro:
        report_lines.append("Notice: 铁磁性体系需要打开自旋极化计算并设置合适初猜磁矩")
        input_suggestion["reason_tags"].append("magnetic_elements")
    if has_lanthanides:
        report_lines.append(f"Notice: 镧系元素{list(species_set & LANTHANIDE_ELEMENTS)}计算开销较大，且通常需要开启自旋极化")
        input_suggestion["reason_tags"].append("lanthanides")    
    if has_heavy_elements:
        report_lines.append(f"Notice: 第5周期往后的重元素体系{list(species_set & HEAVY_ELEMENTS)}计算相对困难，需特别注意输入参数设置")
        input_suggestion["reason_tags"].append("heavy_elements")

    # 4. 生成具体参数建议
    
    # 4.1 自旋与磁矩
    if has_ferro or has_spin_required_elements or has_lanthanides:
        input_suggestion["nspin"] = 2
        default_mag = {}
        for el in species_set:
            if el in FERRO_MAGNETIC_ELEMENTS:
                default_mag[el] = 1.0 if el in ['Ni', 'V'] else 3.0
            elif el in SPIN_REQUIRED_D_ELEMENTS or el in LANTHANIDE_ELEMENTS:
                default_mag[el] = 1.0
        input_suggestion["init_magmom_set"] = default_mag
        
    # 4.2 单原子体系
    if "single_atom" in input_suggestion["reason_tags"]:
        input_suggestion["nspin"] = 2
        input_suggestion["inputs_para"]["mixing_beta"] = 0.1
        input_suggestion["inputs_para"]["mixing_beta_mag"] = 0.1
        input_suggestion["inputs_para"]["mixing_gg0"] = 0.0
        input_suggestion["inputs_para"]["mixing_ndim"] = 20
        input_suggestion["inputs_para"]["smearing_method"] = "fixed"
        input_suggestion["inputs_para"]["gamma_only"] = 1
        if not input_suggestion["init_magmom_set"]:
            input_suggestion["init_magmom_set"] = {el: 1.0 for el in species_set}

    # 4.3 收敛等级
    convergence_levels = [
        (0.01, 0.5),   # Level 0: Tiny
        (0.02, 1.0),   # Level 1: Small
        (0.03, 2.0),   # Level 2: Medium
        (0.04, 3.0),   # Level 3: Large
        (0.05, 5.0),   # Level 4: Huge
        (0.10, 10.0),  # Level 5: Mega
    ]
    
    level_idx = 0
    if atom_count > MEGA_ATOM_COUNT: level_idx = 5
    elif atom_count > HUGE_ATOM_COUNT: level_idx = 4
    elif atom_count > LARGE_ATOM_COUNT: level_idx = 3
    elif atom_count > MEDIUM_ATOM_COUNT: level_idx = 2
    elif atom_count > SMALL_ATOM_COUNT: level_idx = 1
    
    if non_bulk:
        level_idx += 1
        report_lines.append("Notice: 非体相体系结构优化收敛更难，已自动放宽收敛阈值建议。")
        
    level_idx = min(level_idx, len(convergence_levels) - 1)
    force_thr, stress_thr = convergence_levels[level_idx]
    input_suggestion["inputs_para"]["force_thr_ev"] = force_thr
    input_suggestion["inputs_para"]["stress_thr"] = stress_thr
    
    # 4.4 混合参数与SCF
    if non_bulk or has_d_block or has_lanthanides:
        report_lines.append("Notice: 体系非体相，或含有d区元素或镧系元素，收敛难度高，进行参数调整。")
        input_suggestion["inputs_para"]["scf_nmax"] = 300
        if non_bulk:
            input_suggestion["inputs_para"]["mixing_ndim"] = 20
        if has_ferro or has_lanthanides:
            report_lines.append("Notice: 体系含有铁磁性元素或镧系元素，收敛难度很高，将SCF混合参数mixing_beta设置为0.1，如果依然无法收敛，需进一步调低到0.025。")
            input_suggestion["inputs_para"]["mixing_beta"] = 0.1
            if ("Ni" in species_set) and non_bulk:
                report_lines.append("Notice: 体系为含有Ni原子的非体相，磁态难收敛，将mixing_beta设置为0.025。")
                input_suggestion["inputs_para"]["mixing_beta_mag"] = 0.025
        elif atom_count > HUGE_ATOM_COUNT:
            input_suggestion["inputs_para"]["mixing_beta"] = 0.1
        else:
            input_suggestion["inputs_para"]["mixing_beta"] = 0.4
            
    # 4.5 K点设置
    gamma_only = 0
    if stru_type in ["cluster", "cubic_cluster"]:
        gamma_only = 1
    input_suggestion["inputs_para"]["gamma_only"] = gamma_only
    
    report_lines.append("K点参数说明: 结构识别阶段默认只给出 gamma_only / kspacing 建议；真正执行时由主入口统一按 gamma_only > kspacing > k_points > kpt_file 的运行时优先级处理。")
    default_kspacing = 0.14
    
    if gamma_only == 1:
        input_suggestion["inputs_para"].pop("kspacing", None)
        report_lines.append("K点建议: 建议设置gamma_only=1；此时 INPUT 将不再使用 kspacing，主入口会规范化为 gamma_only=1，并落盘与运行逻辑一致的 1x1x1 KPT 镜像。")
    else:
        suggested_kspacing = default_kspacing
        
        if stru_type == "layer":
            if len(vacuum_axis_indices) == 1:
                vac_idx = vacuum_axis_indices[0]
                ks = [default_kspacing] * 3
                ks[vac_idx] = 1.00 # Vacuum direction
                suggested_kspacing = " ".join(f"{v:.6g}" for v in ks)
                report_lines.append(f"K点建议(layer): 识别到真空方向为{['x','y','z'][vac_idx]}，默认建议 kspacing='{suggested_kspacing}'；若同时显式给出 KPT 或 k_points，则仅在 gamma_only / kspacing 未启用时才由主入口采用。")
                
                # Dipole Correction Suggestion
                input_suggestion["dipole_corr"] = 1
                input_suggestion["dipole_corr_direction"] = vac_idx
                report_lines.append(f"偶极校正建议: 表面体系建议在真空方向({['x','y','z'][vac_idx]})开启偶极校正。")
            else:
                report_lines.append(f"K点建议(layer): 默认建议 kspacing='{default_kspacing}'。")
        
        elif stru_type == "string":
            ext_axis = string_info.get("extension_axis") if string_info else None
            if ext_axis is not None and 0 <= ext_axis <= 2:
                ks = [1.00] * 3 # Default vacuum
                ks[ext_axis] = default_kspacing # Extension direction
                suggested_kspacing = " ".join(f"{v:.6g}" for v in ks)
                report_lines.append(f"K点建议(string): 识别到延伸方向为{['x','y','z'][ext_axis]}，默认建议 kspacing='{suggested_kspacing}'；若同时显式给出 KPT 或 k_points，则仅在 gamma_only / kspacing 未启用时才由主入口采用。")
            else:
                report_lines.append(f"K点建议(string): 默认建议 kspacing='{default_kspacing}'。")
        else:
            report_lines.append(f"K点建议: 体相或其他类型默认建议 kspacing='{default_kspacing}'。")
            
        input_suggestion["inputs_para"]["kspacing"] = suggested_kspacing

    # 4.6 对称性
    if non_bulk:
        input_suggestion["inputs_para"]["symmetry"] = 0
        report_lines.append("对称性建议: 非体相默认symmetry=0，仅考虑K空间对称性。")

    # 4.7 反铁磁识别
    afm_msg = check_afm(species_counts, composition_ratios)
    if afm_msg:
        report_lines.append(afm_msg)
        input_suggestion["reason_tags"].append("likely_antiferromagnet")

    return input_suggestion, report_lines


def infer_material_type(ratios: dict):
    """根据元素占比推断材料类型 (Metal, Semiconductor, Insulator)"""
    elements = set(ratios.keys())
    metal_ratio = sum(ratios[e] for e in elements if e in METALS)
    non_metal_ratio = sum(ratios[e] for e in elements if e in NON_METALS)
    
    # 1. Metal
    if metal_ratio > 0.99:
        return "金属/合金", "High"
    
    # 2. Semiconductor
    # IV Group
    iv_ratio = sum(ratios[e] for e in elements if e in SEMICONDUCTORS_IV)
    if iv_ratio > 0.9:
        return "IV族半导体", "High"
    
    # III-V
    iii_ratio = sum(ratios[e] for e in elements if e in SEMICONDUCTORS_III_V_A)
    v_ratio = sum(ratios[e] for e in elements if e in SEMICONDUCTORS_III_V_B)
    if abs(iii_ratio - 0.5) < 0.1 and abs(v_ratio - 0.5) < 0.1 and (iii_ratio + v_ratio) > 0.9:
        return "III-V族半导体", "Medium"
        
    # II-VI
    ii_ratio = sum(ratios[e] for e in elements if e in SEMICONDUCTORS_II_VI_A)
    vi_ratio = sum(ratios[e] for e in elements if e in SEMICONDUCTORS_II_VI_B)
    if abs(ii_ratio - 0.5) < 0.1 and abs(vi_ratio - 0.5) < 0.1 and (ii_ratio + vi_ratio) > 0.9:
        return "II-VI族半导体", "Medium"
        
    # 3. Insulator / Oxide
    if 'O' in elements and non_metal_ratio > 0.5:
        if metal_ratio < 0.4: # e.g. SiO2 (Si=33%), Al2O3 (Al=40%)
             return "氧化物/绝缘体", "Medium"
             
    return None, None

def detect_special_systems(ratios: dict):
    """检测特殊体系：掺杂、高熵合金"""
    msgs = []
    # 1. Doping
    if len(ratios) >= 2:
        sorted_r = sorted(ratios.values())
        if sorted_r[0] < 0.05 and sorted_r[-1] > 0.8: # Minor < 5%, Major > 80%
            msgs.append("Notice: 检测到元素占比极不均匀，可能为掺杂体系 (Doped System)。")
            
    # 2. High Entropy Alloy (HEA)
    # Usually >= 5 elements, ratios between 5% and 35%
    if len(ratios) >= 4: # Relax to 4
        vals = list(ratios.values())
        if all(0.05 <= v <= 0.35 for v in vals):
            msgs.append("Notice: 检测到多主元且占比接近，可能为高熵合金 (High Entropy Alloy)。")
            
    return msgs

def check_afm(species_counts: dict, ratios: dict = None):
    """识别潜在的反铁磁化合物 (支持GCD化学式匹配与占比分析)"""
    try:
        # 方法1: GCD 化学式精确匹配
        counts = {k: int(v) for k, v in species_counts.items() if int(v) > 0}
        g = 0
        for v in counts.values():
            g = v if g == 0 else math.gcd(g, v)
        g = g or 1
        norm = {k: (v // g) for k, v in counts.items()}
        
        afm_targets = [
            {'Mn': 1, 'O': 1}, {'Mn': 2, 'O': 3},
            {'Fe': 1, 'O': 1}, {'Fe': 2, 'O': 3},
            {'Co': 1, 'O': 1}, {'Co': 2, 'O': 3},
            {'Fe': 3, 'O': 4}, {'Co': 3, 'O': 4},
            {'Ni': 1, 'O': 1}, {'Ni': 2, 'O': 3},
            {'Mn': 1, 'S': 1}, {'Fe': 1, 'S': 1},
            {'Fe': 1, 'Cl': 2}, {'Mn': 1, 'F': 2},
            {'Cu': 1, 'O': 1}, {'Cr': 2, 'O': 3},
        ]
        
        def dict_eq(a, b):
            if a.keys() != b.keys(): return False
            for k in a:
                if int(a[k]) != int(b[k]): return False
            return True
            
        afm_hit = [t for t in afm_targets if dict_eq(norm, t)]
        
        # 方法2: 基于元素占比的模糊匹配 (作为补充)
        # 如果精确匹配失败，尝试通过占比判断
        if not afm_hit and ratios:
            magnetic_elements = set(ratios.keys()) & SPIN_REQUIRED_D_ELEMENTS
            anions = set(ratios.keys()) & {'O', 'S', 'F', 'Cl'}
            
            if magnetic_elements and anions and len(ratios) == 2:
                mag_el = list(magnetic_elements)[0]
                mag_ratio = ratios[mag_el]
                # Check common AFM ratios: 1:1(0.5), 2:3(0.4), 3:4(0.428), 1:2(0.33)
                if 0.3 < mag_ratio < 0.55:
                    afm_hit = [{mag_el: "x", list(anions)[0]: "y"}] # Dummy target for msg
                    
        if afm_hit:
            labels = []
            for t in afm_hit:
                parts = []
                for e in sorted(t.keys()):
                    c = t[e]
                    if c == "x" or c == "y": # Fuzzy match
                        parts.append(e)
                    else:
                        parts.append(e + (str(c) if c != 1 else ''))
                labels.append(''.join(parts))
            
            msg = f"Notice: 识别到典型反铁磁化合物配比: {', '.join(labels)}，建议以AFM初猜磁矩进行计算。典型反铁磁化合物包括: MnO, Mn2O3, FeO, Fe2O3, CoO, NiO, MnS, FeS, FeCl2, MnF2"
            
            metal_elements = set().union(SPIN_REQUIRED_D_ELEMENTS, LANTHANIDE_ELEMENTS, ACTINIDE_ELEMENTS)
            metal_atom_count = sum(counts.get(el, 0) for el in metal_elements)
            if metal_atom_count == 1:
                msg += "\nWarning: 当前原胞结构过小，可能无法准确描述结构的反铁磁特性。"
            return msg
    except Exception:
        pass
    return None
