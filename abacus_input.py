from adam_community.tool import Tool
import io
import json
import os
import glob
import re
from pathlib import Path
from typing import Dict, Any, List, Literal
from contextlib import redirect_stdout
from utils.env_setting import get_abacus_pporb_paths
from utils.path_registry import register_path
from utils.kpt_logic import apply_kpt_policy, resolve_kpt_policy, sanitize_extra_input_for_prepare



_SUGGESTION_JSON_RE = re.compile(r"^(?P<base>.+?)_inputs_suggest(?:_\d+)?\.json$", re.IGNORECASE)


def _resolve_stru_and_suggestion_args(stru_file: str, suggestion_file: str | None, cwd: str):
    notices = []
    resolved_stru = stru_file
    resolved_suggestion = suggestion_file
    if isinstance(stru_file, str):
        path = Path(stru_file)
        m = _SUGGESTION_JSON_RE.match(path.name) if path.suffix.lower() == '.json' else None
        if m:
            resolved_suggestion = suggestion_file or stru_file
            base_name = m.group('base')
            candidates = [
                path.parent / base_name,
                path.parent / f"{base_name}.stru",
                path.parent / f"{base_name}.vasp",
                path.parent / f"{base_name}.poscar",
                path.parent / f"{base_name}.cif",
                path.parent / f"{base_name}.xyz",
                Path(cwd) / base_name,
            ]
            for cand in candidates:
                if cand.exists():
                    resolved_stru = str(cand)
                    notices.append(f"检测到 stru_file 实际是建议参数 JSON，已自动改用结构文件: {cand.name}")
                    break
            else:
                raise ValueError(
                    f"stru_file 指向的是建议参数 JSON ({path.name})，但未找到对应结构文件。"
                    f"请显式传入 stru_file=POSCAR/STRU/CIF，并将 suggestion_file 指向 JSON。"
                )
    return resolved_stru, resolved_suggestion, notices



def _parse_loose_json_or_csv(value):
    if value is None:
        return None
    if isinstance(value, (dict, list, tuple, int, float)):
        return value
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except Exception:
        pass
    if ',' in text:
        parts = [p.strip() for p in text.split(',') if p.strip()]
        try:
            return [float(p) for p in parts]
        except Exception:
            return parts
    return value


def _coerce_float(value, ctx: str = '数值') -> float:
    try:
        return float(value)
    except Exception as e:
        raise ValueError(f"{ctx} 不能转换为浮点数：{value}") from e


def _resolve_final_inputs_dir(path_like: str | Path) -> Path:
    p = Path(path_like).absolute()
    if p.is_dir() and (p / 'INPUT').exists() and (p / 'STRU').exists():
        return p
    candidates = []
    if p.is_dir():
        for child in p.iterdir():
            if child.is_dir() and (child / 'INPUT').exists() and (child / 'STRU').exists():
                score = 10 if child.name == '000000' else 0
                candidates.append((score, child))
            elif child.is_dir():
                for sub in child.iterdir():
                    if sub.is_dir() and (sub / 'INPUT').exists() and (sub / 'STRU').exists():
                        score = 5 + (10 if sub.name == '000000' else 0)
                        candidates.append((score, sub))
    if candidates:
        candidates.sort(key=lambda x: x[0], reverse=True)
        return candidates[0][1]
    return p


def _rewrite_atom_line_with_mag(line: str, mag_value: float) -> str:
    prefix = line.rstrip('\n')
    prefix = line.rstrip('\n')
    tokens = prefix.split()
    if len(tokens) < 6:
        return line
    core = tokens[:6]
    tail = tokens[6:]
    kept = []
    i = 0
    while i < len(tail):
        tok = tail[i]
        if tok == 'mag':
            i += 2
            continue
        kept.append(tok)
        i += 1
    kept += ['mag', f'{float(mag_value):.8f}']
    return '    ' + ' '.join(core + kept) + '\n'


def _patch_stru_magmoms(stru_path: Path, element_sequence_map: dict[str, list[float]] | None, site_magmoms) -> bool:
    if not stru_path.exists():
        return False
    lines = stru_path.read_text(encoding='utf-8', errors='ignore').splitlines(True)
    out = []
    in_positions = False
    current_element = None
    remaining = 0
    global_index = 0
    elem_ptr: dict[str, int] = {}
    changed = False

    def site_value(idx1: int):
        if site_magmoms is None:
            return None
        if isinstance(site_magmoms, dict):
            if idx1 in site_magmoms:
                return _coerce_float(site_magmoms[idx1], f'site_magmoms[{idx1}]')
            if str(idx1) in site_magmoms:
                return _coerce_float(site_magmoms[str(idx1)], f'site_magmoms[{idx1}]')
            return None
        if isinstance(site_magmoms, (list, tuple)):
            if 1 <= idx1 <= len(site_magmoms):
                return _coerce_float(site_magmoms[idx1 - 1], f'site_magmoms[{idx1}]')
            return None
        return None

    for line in lines:
        stripped = line.strip()
        if stripped == 'ATOMIC_POSITIONS':
            in_positions = True
            current_element = None
            remaining = 0
            out.append(line)
            continue
        if not in_positions:
            out.append(line)
            continue
        if stripped in ('Direct', 'Cartesian', 'Cartesian_angstrom'):
            out.append(line)
            continue
        if current_element is None and stripped:
            current_element = stripped
            out.append(line)
            continue
        if current_element is not None and remaining == 0 and stripped:
            out.append(line)
            # skip magmom and atom count lines
            if stripped.replace('.', '', 1).replace('-', '', 1).isdigit():
                # next non-empty line might be atom count; detect integer only
                try:
                    int_val = int(float(stripped))
                    if '.' not in stripped and 'e' not in stripped.lower():
                        remaining = int_val
                except Exception:
                    pass
            continue
        if current_element is not None and remaining > 0 and stripped:
            global_index += 1
            mag_val = site_value(global_index)
            if mag_val is None and element_sequence_map and current_element in element_sequence_map:
                ptr = elem_ptr.get(current_element, 0)
                seq = element_sequence_map[current_element]
                if ptr < len(seq):
                    mag_val = _coerce_float(seq[ptr], f'init_mag[{current_element}][{ptr}]')
                elif seq:
                    mag_val = _coerce_float(seq[-1], f'init_mag[{current_element}][-1]')
                elem_ptr[current_element] = ptr + 1
            if mag_val is not None:
                line = _rewrite_atom_line_with_mag(line, mag_val)
                changed = True
            out.append(line)
            remaining -= 1
            if remaining == 0:
                current_element = None
            continue
        out.append(line)
    if changed:
        stru_path.write_text(''.join(out), encoding='utf-8')
    return changed


def _split_prepare_and_patch_magmoms(init_mag, site_magmoms):
    parsed_init_mag = _parse_loose_json_or_csv(init_mag) or {}
    parsed_site = _parse_loose_json_or_csv(site_magmoms)
    if parsed_site is None:
        site_patch = None
    elif isinstance(parsed_site, dict):
        site_patch = {str(k) if not isinstance(k,int) else k: v for k, v in parsed_site.items()}
    elif isinstance(parsed_site, (list, tuple)):
        site_patch = list(parsed_site)
    else:
        site_patch = parsed_site

    prepare_init_mag = {}
    element_seq_patch = {}
    if isinstance(parsed_init_mag, dict):
        for atom, mag in parsed_init_mag.items():
            if isinstance(mag, (list, tuple)):
                vals = [_coerce_float(v, f'init_mag[{atom}]') for v in mag]
                if vals:
                    prepare_init_mag[atom] = vals[0]
                    element_seq_patch[atom] = vals
            else:
                prepare_init_mag[atom] = _coerce_float(mag, f'init_mag[{atom}]')
    else:
        prepare_init_mag = parsed_init_mag
    return prepare_init_mag, element_seq_patch, site_patch

class abacus_worker_input_prepare(Tool, calltype="python"):
    """
    用于准备ABACUS计算任务输入文件的L2工具。它用于根据目标结构和输入的信息，准备ABACUS计算任务输入，生成计算输入文件夹，其中主要包括输入设置文件INPUT，结构文件STRU，以及赝势和轨道。该工具能根据用户的需求编辑INPUT参数。在准备ABACUS计算任务，或者是将CIF/POSCAR格式转化为ABACUS计算所需的STRU格式时，都请你调用该工具。如果用户有特别的输入文件准备要求，请你通过查询知识库，结合对工具参数的理解，进行正确的输入文件设置。
    
    Args:
        stru_file (str)  :  [PATH_REQUIRED] 必需。 以poscar，cif或ABACUS/STRU格式存储的结构文件的所在路径。该结构文件将被用于ABACUS计算任务。
        stru_type (Literal["poscar", "cif", "abacus/stru"], optional)  : 可选。结构文件类型，可以是"poscar"，"cif"或"abacus/stru"，"poscar"即为POSCAR格式或.vasp格式，"abacus/stru"即为ABACUS的结构文件格式STRU或.stru。默认值为"abacus/stru"。
        job_type (Literal["scf", "relax", "cell-relax", "md"], optional)  : 可选。INPUT文件的计算任务类型设置，可以是"scf"（自洽计算，单点能计算）, "relax"（结构优化）, "cell-relax"（晶格结构优化）, "md"（分子动力学模拟）。默认值为"scf"。在用户需要开展能带、DOS、声子谱、弹性常量、EOS等性质计算时，默认先进行结构优化，对非三维体相结构进行“relax”，对三维体相结构进行“cell-relax"，并在准备好输入文件后，先进行（晶格）结构优化，再调用对应的L2工具计算相关性质。若结构已经过优化，请你将任务类型设置为"scf"，并在准备好输入文件后调用对应的L2工具计算相关性质。
        lcao (Literal[0, 1], optional)  : 可选。基组类型选择，该值仅可以是0或者1，分别代表使用平面波(PW)基组或原子轨道(LCAO)基组。默认为1。
        nspin (Literal[1, 2, 4], optional) : 可选。自旋自由度，该值仅可以是1，2或4，分别代表无自旋极化，共线自旋极化和非共线自旋极化。默认值为1。如果用户的体系里包含需要打开自旋极化的过渡金属元素，则你应当将自旋自由度设置为2。如果用户想对**铁磁性**或反铁磁、亚铁磁等磁性体系进行计算，则你**必须**将nspin设置为2。
        soc (Literal[0, 1], optional) : 可选。是否使用自旋轨道耦合（SOC），该值仅可以是0或者1，分别代表不使用或使用。默认值为0。
        dft_functional (Literal["lda", "scan", "hse", "pbe", "pbe0"], optional): 可选，泛函类型，默认为pbe。
        dftu (Literal[0, 1], optional) : 可选。是否使用DFT+U，该值仅可以是0或者1，分别代表不使用或使用。默认值为0。
        dftu_param (Dict[str, Any], optional) : 可选。DFT+U参数，默认值为空字典{}。支持两种DFT+U参数的格式：
            - 简单格式：{"atom1": U1, "atom2": U2, ...}，其中atom1, atom2, ...为元素符号，U1, U2, ...为对应元素的DFT+U参数（Hubbard U值），单位为eV。此格式下，轨道类型将根据元素类别信息推断。例如：{"Fe": 4, "Ti": 1} 表示Fe元素的U值为4 eV，Ti元素的U值为1 eV。
            - 详细格式：{"atom1": ["orbital_1", U1], "atom2": ["orbital_2", U2], ...}，其中atom1, atom2, ...为元素符号，"orbital_1", "orbital_2", ...为原子轨道类型，支持的值为 {'s', 'p', 'd', 'f'}，U1, U2, ...为对应元素对应轨道的DFT+U参数（Hubbard U值），单位为eV。例如：{"Fe": ["d", 4], "O": ["p", 1]} 表示Fe元素的d轨道U值为4 eV，O元素的p轨道U值为1 eV。
        init_mag (dict, optional) : 可选。结构内元素的初始磁矩，默认值为空字典{}，仅当nspin不为1，打开自旋极化时才有效。其输入需要是一个类似于{"atom1": m1, "atom2": m2, ...}的字典，其中atom1, atom2, ...为元素符号，m1, m2, ...为对应元素的初始磁矩。例如：{"Fe": 3, "Ni": 2}。你可以按照结构识别工具给出的建议，结合用户需求，设置初始磁矩。
        afm (Literal[0, 1], optional) : 可选。是否使用AFM（反铁磁）初始磁矩，该值仅可以是0或者1，分别代表不使用或使用。默认值为0。如果使用，则结构中一半原子的初始磁矩会被乘-1。该值仅在用户强调要进行反铁磁（anti-ferromagnetic, afm）计算时才需要设置为1。
        dipole_corr (Literal[0, 1], optional) : 可选，默认不设置。是否使用偶极校正，该值仅可以是0或者1，分别代表不使用或使用。除非用户强调或者结构识别工具建议，否则不建议开启该选项。
        dipole_corr_direction (Literal[0, 1, 2], optional) : 可选，默认不设置。偶极校正方向，需要是真空层方向。该值仅可以是0, 1, 2，分别代表在a, b, c方向上进行dipole correction。
        n_gpu (Literal[0, 1], optional) : 可选。GPU卡数选择，默认值为1，代表单卡计算；仅使用CPU时设置为0。暂不开放多卡计算。
        suggestion_file (str, optional): [PATH_REQUIRED] 可选。默认不设置。由结构识别工具生成的建议参数JSON文件路径，工具将自动加载并应用其中的建议参数，除非用户显式指定了这些参数。该路径不显式设置时，工具将根据stru_file的名称自动寻找建议参数JSON文件路径。
        note (str): 由AI命名的任务备注，用于标识本次执行的具体任务点（例如 "Fe_inputs"）。
        extra_input (dict, optional) : 可选，默认值为空字典{}。ABACUS输入文件生成时所需的额外输入参数。当且仅当用户有建议参数文件无法满足的特殊输入参数设置需求时，通过该字典传入相关的参数。参数需要是ABACUS支持的输入参数，以下列出几个常见参数供你快速使用，关于输入参数的具体信息你可以访问ABACUS知识库。
            - vdw_method (str, optional): 范德华较正类型，默认为None，即不使用。如果用户强调使用，请在'd3_0'和'd3_bj'中选择，默认选择'd3_0'。
            - force_thr_ev (float, optional): 结构优化的原子受力收敛阈值，单位为eV/Ang。
            - stress_thr (float, optional): 晶格结构优化的结构应力收敛阈值，单位为kbar。
            - mixing_beta (float, optional): ABACUS电子步计算时的电荷密度混合参数，该值必须在(0,1)范围内取值，用于控制ABACUS的电子步收敛情况。如果用户的体系电子步（即SCF计算）收敛困难，可以从0.4开始，逐步降低该值为0.1或0.025。
            - smearing_method (str, optional): 电子步计算的电子温度展宽方法，可选值为"gauss", "fd", "mp", "mp2", "cold"和"fixed"。默认值为"gauss"。
            - smearing_sigma (float, optional): 电子步计算的电子温度展宽宽度，单位为Ry。默认值为0.015。
            - kspacing (float | List[float] | str, optional): 使用 kspacing 生成 KPT；支持单值或三个方向的值。
            - k_points (List[int] | str, optional): 显式指定 K 点网格，例如 [2, 1, 1] 或 "2x1x1"。该参数不会直接传给 ABACUS，而是在 prepare 后由主入口统一生成 KPT 文件。
            - kpt_file (str, optional): 用户上传/指定的现成 KPT 文件路径。若提供，则最终直接采用该文件。
            - gamma_only (int, optional): K点设置是否选择Gamma点，默认值为0。当K点设置选择Gamma点时，该值设置为1，同时，需去掉INPUT文件里的K点设置参数kspacing。
            - K 点运行时优先级：gamma_only > kspacing > k_points > kpt_file。也就是说，ABACUS 原生 INPUT 关键词优先；仅当前两者未启用时，显式网格或外部 KPT 才真正决定运行。
            
    
    Raises:
        FileNotFoundError: 如果结构文件不存在，或者赝势库路径不存在。
        ValueError: 如果使用了原子轨道（LCAO）基组，但未提供轨道库路径。
        RuntimeError: 如果在生成输入设置文件INPUT时出错。
    """
    DISPLAY_NAME = "ABACUS计算任务准备工具"
    CONDA_ENV = 'abacus-env'
    NETWORK = False
    collection_name = "ABACUS"
    PARTITION = "cpu"
    SIF = "abacus:1.0.5"
    LEVEL = 2
    # 暂不开放用户自定义赝势轨道
    # use_specific_pp_orb (int, optional)  :  可选。是否使用用户自己上传的赝势轨道文件，该值仅可以是0或者1，分别代表不使用或使用。默认值为0。
    # pp_path (str, optional)       : 可选。赝势库文件夹，默认值为服务器上的赝势库文件夹路径，当且仅当use_specific_pp_orb为1时，此值有效。
    # orb_path (str, optional)      : 可选。轨道库文件夹，默认值为服务器上的轨道库文件夹路径，当且仅当use_specific_pp_orb为1时，此值有效。
    
    def call(self, kwargs):
        try:
            from abacusagent.modules.submodules.abacus import abacus_prepare
        except ImportError as e:
            raise ImportError("Cannot properly import modules from abacus-agent-tools, please check !") from e
        cwd = os.getcwd()
        
        pp_path, orb_path = get_abacus_pporb_paths()
        stru_file      = kwargs['args'].get('stru_file')
        stru_type      = kwargs['args'].get('stru_type', 'abacus/stru')
        job_type       = kwargs['args'].get('job_type', 'scf')
        lcao           = kwargs['args'].get('lcao', 1)
        nspin          = kwargs['args'].get('nspin', 1)
        soc            = kwargs['args'].get('soc', 0)
        dft_functional = kwargs['args'].get('dft_functional', 'pbe')
        dftu           = kwargs['args'].get('dftu', 0)
        dftu_param     = kwargs['args'].get('dftu_param', {})
        init_mag       = kwargs['args'].get('init_mag', {})
        site_magmoms  = kwargs['args'].get('site_magmoms', None)
        afm            = kwargs['args'].get('afm', 0)
        dipole_corr = kwargs['args'].get('dipole_corr', 0)
        dipole_corr_direction = kwargs['args'].get('dipole_corr_direction', None)
        n_gpu = kwargs['args'].get('n_gpu', kwargs['args'].get('use_gpu', 1))
        raw_extra_input = kwargs['args'].get('extra_input', {})
        extra_input    = dict(raw_extra_input) if isinstance(raw_extra_input, dict) else {}
        suggestion_file = kwargs['args'].get('suggestion_file', None)

        stru_file, suggestion_file, path_notices = _resolve_stru_and_suggestion_args(stru_file, suggestion_file, cwd)
        for _msg in path_notices:
            print(f"Notice: {_msg}")

        # ----------------------------------------------------------------------
        # Suggestion File Loading Logic (Explicit > Implicit > None)
        # ----------------------------------------------------------------------
        suggestion = None
        loaded_suggestion_path = None

        if suggestion_file:
            # Case 1: Explicitly provided
            if not os.path.exists(suggestion_file):
                raise FileNotFoundError(f"用户指定的建议参数文件不存在: {suggestion_file}")
            loaded_suggestion_path = suggestion_file
            print(f"使用用户指定的建议参数文件: {loaded_suggestion_path}")
        else:
            # Case 2: Implicit auto-discovery
            # Naming convention from stru_identifier: base_noext + "_inputs_suggest.json"
            try:
                stru_path_obj = Path(stru_file).absolute()
                base_noext = os.path.splitext(str(stru_path_obj))[0]
                
                # List of possible suggestion file names to check
                candidates = []
                
                # 1. Direct match: struct.cif -> struct_inputs_suggest.json
                candidates.append(base_noext + "_inputs_suggest.json")
                
                # 2. Stripping '_checked' suffix (generated by stru_identifier)
                # e.g. struct_checked.vasp -> struct_inputs_suggest.json
                if base_noext.endswith("_checked"):
                    stripped_base = base_noext[:-8] # remove "_checked"
                    candidates.append(stripped_base + "_inputs_suggest.json")
                
                # 3. Stripping '_checked' suffix (relative path check)
                cwd_candidates = []
                base_stem = stru_path_obj.stem
                cwd_candidates.append(Path(cwd) / (base_stem + "_inputs_suggest.json"))
                if base_stem.endswith("_checked"):
                    stripped_stem = base_stem[:-8]
                    cwd_candidates.append(Path(cwd) / (stripped_stem + "_inputs_suggest.json"))

                # Check existence
                for path in candidates:
                    if os.path.exists(path):
                        loaded_suggestion_path = path
                        print(f"自动发现关联的结构识别建议文件: {loaded_suggestion_path}")
                        break
                
                if not loaded_suggestion_path:
                    for path_obj in cwd_candidates:
                        if path_obj.exists():
                            loaded_suggestion_path = str(path_obj)
                            print(f"自动发现关联的结构识别建议文件(CWD): {loaded_suggestion_path}")
                            break
                            
            except Exception as e:
                print(f"自动寻找建议文件时发生轻微错误(将被忽略): {e}")

        if loaded_suggestion_path:
            try:
                with open(loaded_suggestion_path, 'r') as f:
                    suggestion = json.load(f)
                print("成功加载建议参数。")
            except Exception as e:
                print(f"Warning: 读取建议文件 {loaded_suggestion_path} 失败 ({e})，将忽略建议参数。")
                suggestion = None
        else:
            print("未加载结构识别建议参数，将使用默认设置。")
        # ----------------------------------------------------------------------

        # deal with pp and orb
        # if use_specific_pp_orb == 1:
        #     try:
        #         pp_path = kwargs['args'].get('pp_path')
        #         orb_path = kwargs['args'].get('orb_path')
        #     except:
        #         raise ValueError("使用用户自己上传的赝势轨道文件时，必须同时并正确提供赝势库路径和轨道库路径。")
        
        prepare_init_mag, element_seq_patch, site_patch = _split_prepare_and_patch_magmoms(init_mag, site_magmoms)

        # parse all needed Literal[0, 1] to bool (except for charge part)
        os.environ["ABACUS_PP_PATH"] = pp_path
        os.environ["ABACUS_ORB_PATH"] = orb_path
        
        # setting basic input parameters by suggestion file
        # 用户主动设置优先：仅当用户未提供对应参数时，才采用建议参数
        if suggestion:
            suggest_nspin = suggestion.get('nspin')
            if 'nspin' not in kwargs['args'] and isinstance(suggest_nspin, int):
                nspin = suggest_nspin
            suggest_init = suggestion.get('init_magmom_set')
            if ('init_mag' not in kwargs['args'] or not init_mag) and isinstance(suggest_init, dict):
                init_mag = suggest_init
            
            # Load suggested dipole correction flag
            suggest_dipole_corr = suggestion.get('dipole_corr')
            if 'dipole_corr' not in kwargs['args'] and isinstance(suggest_dipole_corr, int):
                dipole_corr = suggest_dipole_corr

            # Load suggested dipole correction direction
            if 'dipole_corr_direction' not in kwargs['args'] or dipole_corr_direction is None:
                dipole_corr_direction = suggestion.get('dipole_corr_direction', dipole_corr_direction)

            inputs_para = suggestion.get('inputs_para', {}) if isinstance(suggestion.get('inputs_para', {}), dict) else {}
            for k, v in inputs_para.items():
                if v is not None:
                    extra_input.setdefault(k, v)

        # 顶层 K 点参数也允许直接传入主入口，优先级高于 suggestion_file 的默认建议
        for key in ('kspacing', 'gamma_only'):
            if key in kwargs['args'] and kwargs['args'].get(key) is not None:
                extra_input[key] = kwargs['args'].get(key)

        # 统一解析 KPT 策略。注意：kpt_file / k_points 不直接传给 abacus_prepare，
        # 而是在 prepare 完成后由主入口统一落盘为显式 KPT 文件。
        kpt_policy = resolve_kpt_policy(kwargs.get('args', {}), extra_input)

        lcao = False if lcao == 0 else True
        soc = False if soc == 0 else True
        dftu = False if dftu == 0 else True
        afm = False if afm == 0 else True
        
        # normalize job_type
        job_type_raw = str(job_type).lower() if job_type is not None else 'scf'
        job_type_norm = job_type_raw.replace('_', '-').replace(' ', '')
        if ('cell' in job_type_norm and 'relax' in job_type_norm) and job_type_norm not in ['relax', 'cell']:
            job_type_norm = 'cell-relax'
        valid_jobs = {'scf', 'relax', 'cell-relax', 'md'}
        property_alias = {
            'eos', 'nscf', 'band', 'bands', 'dos', 'pdos', 'phonon', 'ph', 'elastic', 'elastics'
        }
        if job_type_norm in property_alias:
            print(f"job_type='{job_type}' 不属于输入文件准备工具支持的类别，已重置为 'scf'。请使用相应性质计算L2工具开展该任务。")
            job_type_norm = 'scf'
        if job_type_norm not in valid_jobs:
            print(f"检测到不规范的 job_type='{job_type}'，已尝试规范处理。若不在支持集合{sorted(list(valid_jobs))}内，将按 'scf' 处理。")
            job_type_norm = job_type_norm if job_type_norm in valid_jobs else 'scf'
        job_type = job_type_norm
        
        # force_thr_ev should not be too small in default
        for k, v in {'out_chg': -1, 'scf_nmax': 100, 'force_thr_ev': 0.05}.items():
            extra_input.setdefault(k, v)
        
        # dft_functional setting
        use_strict_exx = 0 # do not support modification
        extra_input.setdefault('dft_functional', dft_functional)
        if dft_functional in ['hse', 'pbe0']:
            for k, v in {'exx_separate_loop': 1, 'exx_hybrid_step': 100}.items():
                extra_input.setdefault(k, v)
            if use_strict_exx == 0:
                for k, v in {'exx_ccp_rmesh_times': 1, 'exx_dm_threshold': 1e-3, 'exx_real_number': 1}.items():
                    extra_input.setdefault(k, v)

        # calculation device setting
        device = 'gpu' if n_gpu != 0 else 'cpu'
        extra_input.setdefault('device', device)
        ks_solver = ('elpa' if n_gpu != 1 else 'cusolver') if lcao else 'dav_subspace'
        extra_input.setdefault('ks_solver', ks_solver)
        if not lcao:
            extra_input.setdefault('pw_diag_ndim', '2')
        # for relax and cell-relax, setting relax_method
        if job_type == 'relax':
            extra_input['relax_method'] = 'bfgs_trad'
            extra_input.setdefault('relax_nmax', 100)
        elif job_type == 'cell-relax':
            extra_input['relax_method'] = 'cg'
            extra_input.setdefault('relax_nmax', 100)
        
        # dipole correction setting
        if dipole_corr != 0:
            extra_input['efield_flag'] = 1
            extra_input['dip_cor_flag'] = 1
            if dipole_corr_direction in [0, 1, 2]:
                extra_input['efield_dir'] = dipole_corr_direction
            else:
                raise ValueError("Dipole correction direction is not properly specified while dipole correction is enabled.")

        # smearing method validation
        if 'smearing_method' in extra_input:
            if extra_input['smearing_method'] not in ['gauss', 'fd', 'mp', 'mp2', 'cold', 'fixed']:
                raise ValueError("smearing_method is not valid, should be one of ['gauss','fd','mp','mp2','cold','fixed']")
            
        # atomic initial magnetic moment print-out
        if isinstance(init_mag, dict):
            for atom, mag in init_mag.items():
                print(f"原子 {atom} 的初始磁矩将被设置为 {mag}")
        elif element_seq_patch or site_patch is not None:
            print(f"检测到按元素/按原子磁矩设置，将在 prepare 后回写 STRU。")

        prepare_extra_input = sanitize_extra_input_for_prepare(extra_input)

        # use abacus-agent-tools
        # transfer stru_file to absolute path
        stru_file_used = Path(stru_file).absolute()
        with redirect_stdout(io.StringIO()):
            abacus_prepare_results = abacus_prepare(
                stru_file = stru_file_used,
                stru_type = stru_type,
                job_type = job_type,
                lcao = lcao,
                nspin = nspin,
                soc = soc,
                dftu = dftu,
                dftu_param = dftu_param,
                init_mag = prepare_init_mag,
                afm = afm,
                extra_input = prepare_extra_input)

        if not isinstance(abacus_prepare_results, dict):
            raise RuntimeError("输入准备返回结果格式不合法")
        if abacus_prepare_results.get("message"):
            raise RuntimeError(f"ABACUS计算任务准备失败！{abacus_prepare_results['message']}")

        raw_inputs_dir = abacus_prepare_results['abacus_inputs_dir']
        abacus_inputs_dir = _resolve_final_inputs_dir(raw_inputs_dir)

        # 若提供了元素列表磁矩或按原子磁矩，则在最终 STRU 上回写，避免出现列表磁矩未展开的问题
        stru_path_final = Path(abacus_inputs_dir) / 'STRU'
        patched = _patch_stru_magmoms(stru_path_final, element_seq_patch, site_patch)
        if patched:
            print(f"已根据按元素/按原子磁矩设置回写最终 STRU：{stru_path_final.name}")

        # prepare 阶段完成后，统一落地 KPT 文件，避免“前端展示”和“底层实际执行”不一致
        kpt_report = apply_kpt_policy(abacus_inputs_dir, kpt_policy)

        input_path = Path(abacus_inputs_dir) / 'INPUT'
        if input_path.exists():
            input_content = input_path.read_text(encoding='utf-8')
        else:
            input_content = abacus_prepare_results['input_content']
        input_files = os.listdir(abacus_inputs_dir)
        input_file_names = [str(Path(file).name) for file in input_files]
        rel_inputs_dir = os.path.relpath(str(abacus_inputs_dir), os.getcwd())
        kpt_path = Path(abacus_inputs_dir) / 'KPT'
        rel_kpt_path = os.path.relpath(str(kpt_path), os.getcwd()) if kpt_path.exists() else ''
        print(f"K 点策略已统一处理：{kpt_report.get('strategy')}。说明：{kpt_report.get('message', '')}")
        if kpt_report.get('grid'):
            print(f"最终 K 点网格：{kpt_report.get('grid')}")
        if kpt_report.get('kspacing'):
            print(f"对应 kspacing：{kpt_report.get('kspacing')}")
        if kpt_report.get('source_kpt_file'):
            print(f"采用的外部 KPT 文件：{kpt_report.get('source_kpt_file')}")
        for _conflict in kpt_report.get('conflicts', []) or []:
            print(f"K 点冲突说明：{_conflict}")

        # for testing markdown output
        print(f"成功准备好了ABACUS计算任务！该任务所在路径为`{rel_inputs_dir}`, 该任务路径下的输入文件有：{input_file_names}, 其中输入文件INPUT内容为\n```\n{input_content}\n```\n请用户确认输入文件和最终 KPT 是否符合要求。若是，可开展ABACUS计算。")
        
        kwargs['tool_data'] = {
            'abacus_inputs_dir': rel_inputs_dir,
            'kpt_strategy': kpt_report.get('strategy'),
            'generated_kpt_file': rel_kpt_path,
            'raw_abacus_inputs_dir': os.path.relpath(str(raw_inputs_dir), os.getcwd()) if raw_inputs_dir else rel_inputs_dir,
        }
        
        os.chdir(cwd)
        register_path(self, kwargs, 'inputs_dir', rel_inputs_dir)
        

    def inputShow(self, **kwargs):
        return f"准备ABACUS计算任务与所需输入文件，未经指定的计算关键词将被赋予默认值，输入参数为: {kwargs['args']}，请用户确认自己想要的计算参数，并确认生成的输入文件是否符合要求。**请用户注意**：1. 此ABACUS计算任务默认不输出电荷文件，除非你强调需要输出。2. ABACUS计算任务将默认在GPU上进行。"
    
    def outputShow(self, kwargs):
        files = []
        tool_data = kwargs.get('tool_data', {})
        abacus_inputs_dir = tool_data.get('abacus_inputs_dir', '')
        if abacus_inputs_dir and os.path.exists(abacus_inputs_dir):
            input_file = os.path.join(abacus_inputs_dir, 'INPUT')
            if os.path.exists(input_file):
                files.append(input_file)
            kpt_file = os.path.join(abacus_inputs_dir, 'KPT')
            if os.path.exists(kpt_file):
                files.append(kpt_file)
            stru_file = os.path.join(abacus_inputs_dir, 'STRU')
            if os.path.exists(stru_file):
                files.append(stru_file)
        return f"{kwargs['stdout']}", files
        
    def summary(self, kwargs):
        report = "stdout: " + kwargs["stdout"] + "\n" + "stderr: " + kwargs["stderr"] + "\n"
        # summary_message = f"ABACUS计算任务输入文件准备情况：{report}，请你查询知识库，确认INPUT文件中参数是否合法，并在此基础上将输入文件INPUT内容整理成清晰易读的markdown表格格式，表头包括参数，值，以及参数含义说明。请你与用户沟通下一步细节。"
        summary_message = f"ABACUS计算任务输入文件准备情况：{report}，请将输入文件INPUT内容整理成规范的markdown表格格式（开启表格前要换行），表头包括参数，值，以及参数含义说明。同时提醒用户核对最终 KPT 文件是否符合预期。你**必须在这一步停下**，并与用户确认输入文件是否符合要求，以及后续的计算细节。"
        return summary_message
