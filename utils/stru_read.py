from pathlib import Path
from typing import List, Union
import os
import math
import re
import shutil
import tempfile
import numpy as np
from ase import Atoms
from ase.io import read as ase_read
from ase.constraints import FixAtoms
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from pymatgen.core import Structure
import dpdata


BOHR_TO_ANG = 0.529177210903
ZERO_WIDTH_CHARS = ("\ufeff", "\u200b", "\u200c", "\u200d", "\u2060")


def detect_vacuum_info(atoms, vacuum_detect_thr=6.0):
    """
    自动居中结构并识别真空层信息。

    Args:
        atoms (ase.Atoms): 输入结构。
        vacuum_detect_thr (float): 真空层识别阈值(Å)。

    Returns:
        tuple: (vac_thickness_map, vacuum_axes, lengths, pos_ranges)。
            - vac_thickness_map (dict[int,float]): 真空层厚度字典，键 0:A/1:B/2:C。
            - vacuum_axes (list[bool]): 三方向是否存在真空层。
            - lengths (list[float]): 三晶格向量长度。
            - pos_ranges (list[float]): 三方向坐标跨度。
    """
    atoms_centered = atoms.copy()
    atoms_centered.center()
    cell = atoms_centered.get_cell()
    lengths = np.linalg.norm(cell, axis=1)
    pos = atoms_centered.get_positions()
    pos_ranges = [pos[:, i].max() - pos[:, i].min() for i in range(3)]
    vacuum_axes = [pos_ranges[i] <= (lengths[i] - vacuum_detect_thr) for i in range(3)]

    axis_indices = [0, 1, 2]
    vac_thickness_map = {axis_indices[i]: float(lengths[i] - pos_ranges[i]) for i, v in enumerate(vacuum_axes) if v}

    return vac_thickness_map, vacuum_axes, lengths, pos_ranges


def is_cubic_cell(cell_lengths, cell_matrix, min_len, decimals):
    """
    判断晶胞是否近似立方。

    Args:
        cell_lengths (array-like): 三晶格向量长度。
        cell_matrix (array-like): 3×3 晶格矩阵。
        min_len (float): 立方最小边长阈值。
        decimals (int): 比较时四舍五入小数位数。

    Returns:
        bool: 对角相等、非对角近零且边长不小于阈值时为立方。
    """
    diag_equal = (round(cell_matrix[0, 0], decimals) == round(cell_matrix[1, 1], decimals) == round(cell_matrix[2, 2], decimals))
    offdiag_zero = round(float(np.min(cell_matrix)), decimals) == 0.0
    sufficient_size = float(np.min(cell_lengths)) >= float(min_len)
    return diag_equal and offdiag_zero and sufficient_size


def get_structure_info(atoms, vacuum_detect_thr=6.0, cubic_min_length=9.8, symprec_decimal=2):
    """
    统一识别结构类型与基础物理信息，并输出字典结果。
    """
    pbc = atoms.get_pbc()
    pbc_info = [bool(v) for v in (pbc if hasattr(pbc, '__iter__') else [pbc] * 3)]
    is_3d_pbc = all(pbc_info)

    atom_count = len(atoms)
    symbols = atoms.get_chemical_symbols()
    unique_ele, counts = np.unique(symbols, return_counts=True)
    species_counts = {ele: int(n) for ele, n in zip(unique_ele, counts)}
    formula = atoms.get_chemical_formula()
    elements = sorted(set(symbols))
    formula_dict = {el: symbols.count(el) for el in elements}

    stru_type = "unknown"
    vacuum_axes = [None, None, None]
    vacuum_axis_indices = []
    vac_thickness_map = {}
    symmetry_info = {
        "spacegroup_number": None,
        "spacegroup_symbol": None,
        "crystal_system": None,
        "point_group": None
    }
    cell_parameters = None
    layer_info = None
    string_info = None
    volume = None
    density = None
    molar_mass = None

    if is_3d_pbc:
        cellpar = atoms.get_cell_lengths_and_angles()
        cell_parameters = {
            "a": float(cellpar[0]),
            "b": float(cellpar[1]),
            "c": float(cellpar[2]),
            "alpha": float(cellpar[3]),
            "beta": float(cellpar[4]),
            "gamma": float(cellpar[5])
        }
        try:
            volume = float(atoms.get_volume())
            mass_amu = float(sum(atom.mass for atom in atoms))
            density = float((mass_amu * 1.66054) / volume)
            molar_mass = mass_amu
        except Exception:
            pass

        try:
            atoms_clean = Atoms(
                symbols=atoms.get_chemical_symbols(),
                positions=atoms.get_positions(),
                cell=atoms.get_cell(),
                pbc=atoms.get_pbc()
            )
            pymatgen_structure = AseAtomsAdaptor.get_structure(atoms_clean)
            analyzer = SpacegroupAnalyzer(pymatgen_structure, symprec=10 ** (-symprec_decimal))
            symmetry_info["spacegroup_number"] = analyzer.get_space_group_number()
            symmetry_info["spacegroup_symbol"] = analyzer.get_space_group_symbol()
            symmetry_info["crystal_system"] = analyzer.get_crystal_system()
            symmetry_info["point_group"] = analyzer.get_point_group_symbol()
        except Exception as e:
            print(f"Warning: 对称性识别失败: {e}")

        vac_thickness_map, vacuum_axes, lengths, pos_ranges = detect_vacuum_info(atoms, vacuum_detect_thr)
        vacuum_count = sum(1 for v in vacuum_axes if v)
        axis_indices = [0, 1, 2]
        if vacuum_count == 3:
            if is_cubic_cell(lengths, atoms.get_cell(), cubic_min_length, symprec_decimal):
                stru_type = "cubic_cluster"
            else:
                stru_type = "cluster"
        elif vacuum_count == 2:
            stru_type = "string"
            extension_indices = [i for i, is_vac in enumerate(vacuum_axes) if not is_vac]
            if len(extension_indices) == 1:
                string_info = {"extension_axis": axis_indices[extension_indices[0]]}
        elif vacuum_count == 1:
            stru_type = "layer"
            vac_indices = [i for i, is_vac in enumerate(vacuum_axes) if is_vac]
            in_plane_indices = [i for i, is_vac in enumerate(vacuum_axes) if not is_vac]
            if len(vac_indices) == 1 and len(in_plane_indices) == 2:
                vacuum_axis = axis_indices[vac_indices[0]]
                idx1, idx2 = in_plane_indices
                len1 = lengths[idx1]
                len2 = lengths[idx2]
                LENGTH_TOLERANCE = 0.5
                if abs(len1 - len2) <= LENGTH_TOLERANCE:
                    long_axis = axis_indices[idx2]
                    short_axis = axis_indices[idx1]
                elif len1 > len2:
                    long_axis = axis_indices[idx1]
                    short_axis = axis_indices[idx2]
                else:
                    long_axis = axis_indices[idx2]
                    short_axis = axis_indices[idx1]
                layer_info = {
                    "vacuum_axis": vacuum_axis,
                    "long_axis": long_axis,
                    "short_axis": short_axis
                }
        elif vacuum_count == 0:
            stru_type = "bulk"

        vacuum_axis_indices = list(vac_thickness_map.keys())
    else:
        print(f"Warning: 该体系不具备完整三维周期性 (PBC: {pbc_info})，跳过真空层识别。")
        try:
            mass_amu = float(sum(atom.mass for atom in atoms))
            molar_mass = mass_amu
        except Exception:
            pass

    return {
        "stru_type": stru_type,
        "atom_count": atom_count,
        "species_counts": species_counts,
        "pbc_info": pbc_info,
        "vacuum_axes": vacuum_axes,
        "vacuum_axis_indices": vacuum_axis_indices,
        "vac_thickness_map": vac_thickness_map,
        "symmetry_info": symmetry_info,
        "cell_parameters": cell_parameters,
        "layer_info": layer_info,
        "string_info": string_info,
        "formula": formula,
        "elements": elements,
        "formula_dict": formula_dict,
        "volume": volume,
        "density": density,
        "molar_mass": molar_mass
    }


def print_structure_info(stru_info: dict):
    """
    统一打印结构识别信息，使用Markdown格式输出。
    """
    print("\n### 结构基本信息\n")
    print("| 属性 | 值 |")
    print("| :--- | :--- |")
    print(f"| **结构类型** | {stru_info.get('stru_type')} |")
    print(f"| **化学式** | {stru_info.get('formula')} |")
    print(f"| **原子数** | {stru_info.get('atom_count')} |")

    species_str = ", ".join([f"{k}: {v}" for k, v in stru_info.get('species_counts', {}).items()])
    print(f"| **元素组成** | {species_str} |")

    pbc = stru_info.get('pbc_info')
    pbc_str = f"[{', '.join(map(str, pbc))}]" if pbc else "N/A"
    print(f"| **PBC** | {pbc_str} |")

    cellp = stru_info.get("cell_parameters")
    if cellp:
        print("\n#### 晶胞参数\n")
        print("| a (Å) | b (Å) | c (Å) | α (°) | β (°) | γ (°) |")
        print("| :---: | :---: | :---: | :---: | :---: | :---: |")
        print(f"| {cellp['a']:.3f} | {cellp['b']:.3f} | {cellp['c']:.3f} | {cellp['alpha']:.3f} | {cellp['beta']:.3f} | {cellp['gamma']:.3f} |")

    props = []
    if stru_info.get("volume") is not None:
        props.append(f"- **体积**: {stru_info['volume']:.3f} Å³")
    if stru_info.get("density") is not None:
        props.append(f"- **密度**: {stru_info['density']:.3f} g/cm³")
    if stru_info.get("molar_mass") is not None:
        props.append(f"- **摩尔质量**: {stru_info['molar_mass']:.3f} g/mol")

    if props:
        print("\n#### 物理性质\n")
        print("\n".join(props))

    if stru_info.get('stru_type') != 'bulk':
        print("\n#### 结构特征\n")
        vac_axes = stru_info.get('vacuum_axis_indices')
        if vac_axes:
            vac_str = ", ".join([["A", "B", "C"][i] for i in vac_axes])
            print(f"- **真空方向**: {vac_str}")

        lay = stru_info.get("layer_info")
        if lay:
            print(f"- **层状结构信息**:")
            print(f"  - 真空方向: {['A','B','C'][lay['vacuum_axis']]}")
            print(f"  - 面内长轴: {['A','B','C'][lay['long_axis']]}")
            print(f"  - 面内短轴: {['A','B','C'][lay['short_axis']]}")

        string = stru_info.get("string_info")
        if string:
            print(f"- **链状结构信息**: 延伸方向 = {['A','B','C'][string['extension_axis']]}")

    sym = stru_info.get("symmetry_info") or {}
    if sym.get("spacegroup_number"):
        print("\n#### 对称性\n")
        print(f"- **空间群**: {sym.get('spacegroup_symbol')} ({sym.get('spacegroup_number')})")
        print(f"- **晶系**: {sym.get('crystal_system')}")
        print(f"- **点群**: {sym.get('point_group')}")

    print("\n---\n")


def ensure_3d_pbc(atoms, vacuum: float = 10.0):
    """
    使用 ASE 内建方法将结构包裹进带真空的三维晶胞并开启 PBC。
    """
    boxed = atoms.copy()
    boxed.set_pbc([True, True, True])
    boxed.center(vacuum=float(vacuum / 2))
    return boxed


def _read_xyz_to_atoms(file_path: str):
    """
    简单解析 XYZ 文件为 ASE Atoms（无单元信息）。
    """
    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            lines = [ln.strip() for ln in f.readlines()]
        if len(lines) < 3:
            return None
        try:
            n = int(lines[0])
        except Exception:
            return None
        entries = lines[2:2 + n]
        symbols = []
        coords = []
        for ln in entries:
            parts = ln.split()
            if len(parts) < 4:
                return None
            sym = parts[0]
            try:
                x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
            except Exception:
                return None
            symbols.append(sym)
            coords.append([x, y, z])
        return Atoms(symbols=symbols, positions=coords)
    except Exception:
        return None


def _read_text_safely(path: Path):
    if not path.is_file():
        return None
    for enc in ("utf-8", "utf-8-sig"):
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
        except Exception:
            return None
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return None


def _clean_text(text: str) -> str:
    if text is None:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    for ch in ZERO_WIDTH_CHARS:
        text = text.replace(ch, "")
    lines = [ln.rstrip() for ln in text.split("\n")]
    while lines and not lines[0].strip():
        lines.pop(0)
    return "\n".join(lines).rstrip() + "\n"


def _split_nonempty_lines(text: str):
    return [ln.strip() for ln in text.splitlines() if ln.strip()]


def _is_float_token(token: str) -> bool:
    try:
        float(token)
        return True
    except Exception:
        return False


def _is_int_like_token(token: str) -> bool:
    try:
        val = float(token)
    except Exception:
        return False
    return abs(val - round(val)) < 1e-8


def _looks_like_stru(path: Path, text: str = "") -> bool:
    name_upper = path.name.upper()
    if name_upper == "STRU" or path.suffix.lower() == ".stru":
        return True
    if not text:
        return False
    markers = ["LATTICE_CONSTANT", "ATOMIC_SPECIES", "LATTICE_VECTORS", "ATOMIC_POSITIONS"]
    hit = sum(1 for m in markers if m in text)
    return hit >= 3


def _looks_like_cif(path: Path, text: str = "") -> bool:
    if path.suffix.lower() == ".cif":
        return True
    lines = _split_nonempty_lines(text)[:20]
    if not lines:
        return False
    if any(ln.lower().startswith("data_") for ln in lines):
        return True
    joined = "\n".join(lines)
    return ("_cell_" in joined) or ("_atom_site_" in joined)


def _looks_like_poscar(path: Path, text: str = "") -> bool:
    if path.name.upper() in {"POSCAR", "CONTCAR"}:
        return True
    if path.suffix.lower() in {".vasp", ".poscar", ".contcar"}:
        return True
    lines = _split_nonempty_lines(text)
    if len(lines) < 7:
        return False
    if not _is_float_token(lines[1]):
        return False
    for idx in (2, 3, 4):
        parts = lines[idx].split()
        if len(parts) < 3 or not all(_is_float_token(x) for x in parts[:3]):
            return False
    def _all_ints(tokens):
        return bool(tokens) and all(_is_int_like_token(t) for t in tokens)
    line5 = lines[5].split() if len(lines) > 5 else []
    line6 = lines[6].split() if len(lines) > 6 else []
    # VASP4: line5 是数目
    if _all_ints(line5):
        return True
    # VASP5: line5 元素，line6 数目
    if line5 and _all_ints(line6):
        return True
    return False




_SUGGESTION_JSON_RE = re.compile(r"^(?P<base>.+?)_inputs_suggest(?:_\d+)?\.json$", re.IGNORECASE)


def _candidate_structure_paths_from_suggestion(path: Path):
    m = _SUGGESTION_JSON_RE.match(path.name)
    if not m:
        return []
    base_name = m.group('base')
    parent = path.parent
    candidates = [
        parent / base_name,
        parent / f"{base_name}.stru",
        parent / f"{base_name}.vasp",
        parent / f"{base_name}.poscar",
        parent / f"{base_name}.cif",
        parent / f"{base_name}.xyz",
        parent / f"{base_name}.contcar",
        parent / "STRU",
        parent / "POSCAR",
        parent / "CONTCAR",
    ]
    out = []
    seen = set()
    for cand in candidates:
        key = str(cand)
        if key not in seen:
            seen.add(key)
            out.append(cand)
    return out


def _looks_like_suggestion_json(path: Path, text: str = "") -> bool:
    if path.suffix.lower() != '.json':
        return False
    if _SUGGESTION_JSON_RE.match(path.name):
        return True
    text = text or ''
    return 'inputs_para' in text and 'reason_tags' in text

def _detect_structure_format(path: Path, text: str = None) -> str:
    if path.is_dir():
        return "unknown"
    text = text or ""
    if _looks_like_stru(path, text):
        return "stru"
    if _looks_like_cif(path, text):
        return "cif"
    if _looks_like_poscar(path, text):
        return "poscar"
    if path.suffix.lower() == ".xyz":
        return "xyz"
    return "unknown"


def _normalize_stru_text(text: str) -> str:
    text = _clean_text(text)
    if not text.strip():
        return text

    required_blocks = ["LATTICE_CONSTANT", "ATOMIC_SPECIES", "LATTICE_VECTORS", "ATOMIC_POSITIONS"]
    missing = [blk for blk in required_blocks if blk not in text]
    if missing:
        raise ValueError(f"STRU missing required blocks: {', '.join(missing)}")

    lines = text.splitlines()
    out = []

    in_positions = False
    seen_coord_mode = False
    expect_species = False
    expect_mag = False
    expect_count = False
    remain_atoms = 0

    for raw in lines:
        line = raw.rstrip("\n")
        stripped = line.strip()

        if stripped == "ATOMIC_POSITIONS":
            in_positions = True
            seen_coord_mode = False
            expect_species = False
            expect_mag = False
            expect_count = False
            remain_atoms = 0
            out.append("ATOMIC_POSITIONS")
            continue

        if not in_positions:
            out.append(line)
            continue

        if not stripped:
            out.append(line)
            continue

        if not seen_coord_mode:
            out.append(stripped)
            if stripped.lower() in ("direct", "cartesian", "cartesian_angstrom", "cartesian_au"):
                seen_coord_mode = True
                expect_species = True
            continue

        if expect_species:
            out.append(stripped)
            expect_species = False
            expect_mag = True
            continue

        if expect_mag:
            out.append(stripped)
            expect_mag = False
            expect_count = True
            continue

        if expect_count:
            out.append(stripped)
            try:
                remain_atoms = int(float(stripped))
            except Exception:
                remain_atoms = 0
            expect_count = False
            continue

        if remain_atoms > 0:
            parts = stripped.split()
            if len(parts) >= 3 and all(_is_float_token(x) for x in parts[:3]):
                prefix = parts[:3]
                rest = parts[3:]
                normalized = None

                if not rest:
                    normalized = prefix + ["m", "1", "1", "1"]
                elif rest and rest[0].lower() == "m":
                    if len(rest) >= 4 and all(_is_int_like_token(x) for x in rest[1:4]):
                        normalized = prefix + ["m", str(int(float(rest[1]))), str(int(float(rest[2]))), str(int(float(rest[3])))] + rest[4:]
                elif len(rest) >= 3 and all(_is_int_like_token(x) for x in rest[:3]):
                    normalized = prefix + ["m", str(int(float(rest[0]))), str(int(float(rest[1]))), str(int(float(rest[2])))] + rest[3:]

                if normalized is not None:
                    line = " ".join(normalized)
            out.append(line)
            remain_atoms -= 1
            if remain_atoms == 0:
                expect_species = True
            continue

        out.append(line)

    return "\n".join(out).rstrip() + "\n"


def _normalize_poscar_text(text: str) -> str:
    text = _clean_text(text)
    if not text.strip():
        return text
    lines = text.splitlines()
    cleaned = []
    for idx, line in enumerate(lines):
        if idx == 0:
            cleaned.append(line if line.strip() else "Generated by structure normalizer")
        else:
            cleaned.append(line.strip() if idx == 1 else " ".join(line.split()) if line.strip() else "")
    return "\n".join(cleaned).rstrip() + "\n"


def _normalize_cif_text(text: str) -> str:
    text = _clean_text(text)
    if not text.strip():
        return text
    lines = text.splitlines()
    has_data = any(ln.strip().lower().startswith("data_") for ln in lines if ln.strip())
    if not has_data:
        lines = ["data_generated"] + lines
    return "\n".join(lines).rstrip() + "\n"


def _normalize_structure_text(fmt: str, text: str) -> str:
    if fmt == "stru":
        return _normalize_stru_text(text)
    if fmt == "poscar":
        return _normalize_poscar_text(text)
    if fmt == "cif":
        return _normalize_cif_text(text)
    if fmt == "xyz":
        return _clean_text(text)
    return _clean_text(text)


def _extract_move_flags(extra_tokens):
    if not extra_tokens:
        return None, []
    if extra_tokens[0].lower() == "m":
        if len(extra_tokens) >= 4 and all(_is_int_like_token(tok) for tok in extra_tokens[1:4]):
            flags = [int(float(tok)) for tok in extra_tokens[1:4]]
            return flags, extra_tokens[4:]
        return None, extra_tokens
    if len(extra_tokens) >= 3 and all(_is_int_like_token(tok) for tok in extra_tokens[:3]):
        flags = [int(float(tok)) for tok in extra_tokens[:3]]
        return flags, extra_tokens[3:]
    return None, extra_tokens



def _strip_inline_comment(line: str) -> str:
    if line is None:
        return ""
    return line.split("#", 1)[0].strip()


def _nonempty_noncomment_lines(text: str):
    lines = []
    for raw in text.splitlines():
        stripped = _strip_inline_comment(raw)
        if stripped:
            lines.append(stripped)
    return lines


def _looks_like_element_symbol(token: str) -> bool:
    return bool(re.fullmatch(r"[A-Z][a-z]?", token or ""))


def _next_nonempty_noncomment_line(lines, start_idx: int):
    for idx in range(start_idx, len(lines)):
        stripped = _strip_inline_comment(lines[idx])
        if stripped:
            return idx, stripped
    return None, None


def _parse_selective_flags(tokens):
    if not tokens:
        return None
    flags = [tok.upper() for tok in tokens[:3]]
    if len(flags) == 3 and all(flag in {"T", "F"} for flag in flags):
        return [flag == "F" for flag in flags]
    return None


def _quick_parse_poscar_to_atoms(text: str, source_path: str):
    raw_lines = text.splitlines()
    if len(raw_lines) < 8:
        raise ValueError(f"POSCAR内容过短: {source_path}")

    comment = raw_lines[0].strip() if raw_lines else "Generated by quick POSCAR parser"

    line_idx, scale_line = _next_nonempty_noncomment_line(raw_lines, 1)
    if scale_line is None:
        raise ValueError("POSCAR缺少缩放因子行")
    scale_tokens = scale_line.split()
    if not scale_tokens or not all(_is_float_token(tok) for tok in scale_tokens):
        raise ValueError(f"POSCAR缩放因子非法: {scale_line}")
    scale_values = [float(tok) for tok in scale_tokens]
    if len(scale_values) not in {1, 3}:
        raise ValueError("POSCAR缩放因子必须为1个或3个数字")
    scale = scale_values[0] if len(scale_values) == 1 else None

    vecs = []
    cursor = line_idx + 1
    while len(vecs) < 3:
        vec_idx, vec_line = _next_nonempty_noncomment_line(raw_lines, cursor)
        if vec_line is None:
            raise ValueError("POSCAR晶格矢量不完整")
        vec_tokens = vec_line.split()
        if len(vec_tokens) < 3 or not all(_is_float_token(tok) for tok in vec_tokens[:3]):
            raise ValueError(f"POSCAR晶格矢量非法: {vec_line}")
        vecs.append([float(vec_tokens[0]), float(vec_tokens[1]), float(vec_tokens[2])])
        cursor = vec_idx + 1

    cell = np.array(vecs, dtype=float)
    if scale is not None:
        if scale < 0:
            vol = abs(np.linalg.det(cell))
            if vol <= 0:
                raise ValueError("POSCAR晶格体积非法，无法处理负缩放因子")
            factor = (abs(scale) / vol) ** (1.0 / 3.0)
            cell = cell * factor
        else:
            cell = cell * scale
    else:
        if any(v <= 0 for v in scale_values):
            raise ValueError("POSCAR三方向缩放因子必须为正数")
        cell = (cell.T * np.array(scale_values, dtype=float)).T

    species_idx, species_line = _next_nonempty_noncomment_line(raw_lines, cursor)
    if species_line is None:
        raise ValueError("POSCAR缺少元素或原子数行")
    species_tokens = species_line.split()

    counts = None
    species = None
    if species_tokens and all(_is_int_like_token(tok) for tok in species_tokens):
        counts = [int(float(tok)) for tok in species_tokens]
        species = None
        cursor = species_idx + 1
    else:
        species = species_tokens
        if not all(_looks_like_element_symbol(tok) for tok in species):
            raise ValueError(f"POSCAR元素行包含无法识别的元素符号: {species_line}")
        counts_idx, counts_line = _next_nonempty_noncomment_line(raw_lines, species_idx + 1)
        if counts_line is None:
            raise ValueError("POSCAR缺少原子数行")
        count_tokens = counts_line.split()
        if not count_tokens or not all(_is_int_like_token(tok) for tok in count_tokens):
            raise ValueError(f"POSCAR原子数行非法: {counts_line}")
        counts = [int(float(tok)) for tok in count_tokens]
        if len(counts) != len(species):
            raise ValueError("POSCAR元素数与原子数不匹配")
        cursor = counts_idx + 1

    selective = False
    mode_idx, mode_line = _next_nonempty_noncomment_line(raw_lines, cursor)
    if mode_line is None:
        raise ValueError("POSCAR缺少坐标模式行")
    low = mode_line.lower()
    if low.startswith("selective"):
        selective = True
        cursor = mode_idx + 1
        mode_idx, mode_line = _next_nonempty_noncomment_line(raw_lines, cursor)
        if mode_line is None:
            raise ValueError("POSCAR缺少Direct/Cartesian行")
        low = mode_line.lower()

    if low.startswith("direct"):
        coord_mode = "direct"
    elif low.startswith("cart"):
        coord_mode = "cartesian"
    else:
        raise ValueError(f"POSCAR不支持的坐标模式: {mode_line}")

    cursor = mode_idx + 1
    total_atoms = sum(counts)
    if total_atoms <= 0:
        raise ValueError("POSCAR原子总数必须为正数")

    if species is None:
        # 尝试从注释行猜元素（VASP4兼容有限）；若失败则给出明确错误，避免默默生成假元素
        guessed = re.findall(r"[A-Z][a-z]?", comment)
        guessed = [tok for tok in guessed if _looks_like_element_symbol(tok)]
        if len(guessed) == len(counts):
            species = guessed
        else:
            raise ValueError("当前快速POSCAR解析器需要显式元素行（VASP5风格），VASP4请补元素行后再重试")

    symbols = []
    for sp, n in zip(species, counts):
        symbols.extend([sp] * n)

    coords = []
    fixed_indices = []
    atom_read = 0
    while atom_read < total_atoms:
        coord_idx, coord_line = _next_nonempty_noncomment_line(raw_lines, cursor)
        if coord_line is None:
            raise ValueError("POSCAR坐标行数量不足")
        coord_tokens = coord_line.split()
        if len(coord_tokens) < 3 or not all(_is_float_token(tok) for tok in coord_tokens[:3]):
            raise ValueError(f"POSCAR坐标行非法: {coord_line}")
        coords.append([float(coord_tokens[0]), float(coord_tokens[1]), float(coord_tokens[2])])

        if selective:
            fixed_axes = _parse_selective_flags(coord_tokens[3:])
            if fixed_axes is None:
                raise ValueError(f"POSCAR Selective dynamics 标记非法: {coord_line}")
            if all(fixed_axes):
                fixed_indices.append(atom_read)

        atom_read += 1
        cursor = coord_idx + 1

    coords = np.array(coords, dtype=float)
    atoms = Atoms(symbols=symbols, cell=cell, pbc=[True, True, True])
    if coord_mode == "direct":
        atoms.set_scaled_positions(coords)
    else:
        atoms.set_positions(coords)

    if fixed_indices:
        atoms.set_constraint(FixAtoms(indices=fixed_indices))

    return atoms


def _quick_parse_stru_to_atoms(text: str, source_path: str):
    lines = _split_nonempty_lines(text)
    if not lines:
        raise ValueError(f"STRU is empty: {source_path}")

    block_idx = {}
    for idx, line in enumerate(lines):
        if line in {"ATOMIC_SPECIES", "NUMERICAL_ORBITAL", "LATTICE_CONSTANT", "LATTICE_VECTORS", "ATOMIC_POSITIONS"}:
            block_idx[line] = idx

    required = ["ATOMIC_SPECIES", "LATTICE_CONSTANT", "LATTICE_VECTORS", "ATOMIC_POSITIONS"]
    missing = [name for name in required if name not in block_idx]
    if missing:
        raise ValueError(f"STRU missing required blocks: {', '.join(missing)}")

    def next_block_pos(cur_name: str):
        cur_idx = block_idx[cur_name]
        later = [idx for name, idx in block_idx.items() if idx > cur_idx]
        return min(later) if later else len(lines)

    # LATTICE_CONSTANT
    lat_const_line = lines[block_idx["LATTICE_CONSTANT"] + 1]
    lattice_constant = float(lat_const_line.split()[0])
    scale_to_ang = lattice_constant * BOHR_TO_ANG

    # ATOMIC_SPECIES
    species_start = block_idx["ATOMIC_SPECIES"] + 1
    species_end = next_block_pos("ATOMIC_SPECIES")
    species_symbols = []
    for ln in lines[species_start:species_end]:
        parts = ln.split()
        if parts:
            species_symbols.append(parts[0])

    # LATTICE_VECTORS
    lv_start = block_idx["LATTICE_VECTORS"] + 1
    raw_vectors = []
    for i in range(3):
        parts = lines[lv_start + i].split()
        if len(parts) < 3:
            raise ValueError("LATTICE_VECTORS block is incomplete")
        raw_vectors.append([float(parts[0]), float(parts[1]), float(parts[2])])
    cell = np.array(raw_vectors, dtype=float) * scale_to_ang

    # ATOMIC_POSITIONS
    ap_start = block_idx["ATOMIC_POSITIONS"] + 1
    coord_mode = lines[ap_start].lower()
    pos_idx = ap_start + 1

    if coord_mode not in {"direct", "cartesian", "cartesian_angstrom", "cartesian_au"}:
        raise ValueError(f"Unsupported ATOMIC_POSITIONS mode: {coord_mode}")

    symbols = []
    raw_coords = []
    fixed_indices = []

    while pos_idx < len(lines):
        species = lines[pos_idx].split()[0]
        pos_idx += 1

        if pos_idx >= len(lines):
            raise ValueError("STRU ended unexpectedly after species line")
        _mag_line = lines[pos_idx]
        pos_idx += 1

        if pos_idx >= len(lines):
            raise ValueError("STRU ended unexpectedly after magnetic moment line")
        atom_count = int(float(lines[pos_idx].split()[0]))
        pos_idx += 1

        for _ in range(atom_count):
            if pos_idx >= len(lines):
                raise ValueError("STRU atomic positions count does not match coordinate lines")
            parts = lines[pos_idx].split()
            pos_idx += 1
            if len(parts) < 3 or not all(_is_float_token(tok) for tok in parts[:3]):
                raise ValueError(f"Invalid atomic position line: {' '.join(parts)}")

            coord = [float(parts[0]), float(parts[1]), float(parts[2])]
            move_flags, _remaining = _extract_move_flags(parts[3:])
            atom_index = len(symbols)
            if move_flags == [0, 0, 0]:
                fixed_indices.append(atom_index)

            symbols.append(species)
            raw_coords.append(coord)

    if not symbols:
        raise ValueError("No atoms parsed from STRU")

    raw_coords = np.array(raw_coords, dtype=float)
    if coord_mode == "direct":
        atoms = Atoms(symbols=symbols, cell=cell, pbc=[True, True, True])
        atoms.set_scaled_positions(raw_coords)
    elif coord_mode == "cartesian_angstrom":
        atoms = Atoms(symbols=symbols, positions=raw_coords, cell=cell, pbc=[True, True, True])
    elif coord_mode == "cartesian_au":
        atoms = Atoms(symbols=symbols, positions=raw_coords * BOHR_TO_ANG, cell=cell, pbc=[True, True, True])
    else:  # cartesian
        atoms = Atoms(symbols=symbols, positions=raw_coords * scale_to_ang, cell=cell, pbc=[True, True, True])

    if fixed_indices:
        atoms.set_constraint(FixAtoms(indices=fixed_indices))

    return atoms


def _is_valid_atoms(obj) -> bool:
    return isinstance(obj, Atoms) and len(obj) > 0



def _safe_error_message(e: Exception) -> str:
    msg = str(e).strip()
    return f"{type(e).__name__}: {msg}" if msg else type(e).__name__


def _try_ase(structure_path: str, fmt: str = None):
    try:
        if fmt:
            obj = ase_read(structure_path, format=fmt)
        else:
            obj = ase_read(structure_path)
        if _is_valid_atoms(obj):
            return obj, None
        return None, "ASE returned empty Atoms"
    except Exception as e:
        return None, _safe_error_message(e)


def _try_pymatgen(structure_path: str):
    try:
        pmg_stru = Structure.from_file(structure_path)
        obj = AseAtomsAdaptor.get_atoms(pmg_stru)
        if _is_valid_atoms(obj):
            return obj, None
        return None, "pymatgen returned empty Atoms"
    except Exception as e:
        return None, _safe_error_message(e)


def _try_dpdata(structure_path: str, fmt_hints=None):
    fmt_hints = fmt_hints or []
    tried_messages = []

    try:
        dp_sys = dpdata.System(structure_path, fmt='auto')
        obj = dp_sys.to_ase_structure()
        if isinstance(obj, list):
            obj = obj[-1] if obj else None
        if _is_valid_atoms(obj):
            return obj, None
        tried_messages.append("auto: empty Atoms")
    except Exception as e:
        tried_messages.append(f"auto: {_safe_error_message(e)}")

    common_fmts = [
        'abacus/stru',
        'abacus/scf',
        'abacus/relax',
        'abacus/md',
        'vasp/poscar',
        'vasp/contcar',
        'vasp/outcar',
        'vasp/xml',
        'qe/pw/scf',
        'extxyz',
        'lammps/dump',
        'lammps/lmp',
        'deepmd/raw',
        'deepmd/npy',
        'deepmd/npy/mixed',
        'ase/traj',
        'cp2k/output',
        'pwmat/output',
        'fhi_aims/output',
        'fhi_aims/scf',
    ]
    ordered = []
    for item in fmt_hints + common_fmts:
        if item not in ordered:
            ordered.append(item)

    for fmt in ordered:
        try:
            dp_sys = dpdata.System(structure_path, fmt=fmt)
            obj = dp_sys.to_ase_structure()
            if isinstance(obj, list):
                obj = obj[-1] if obj else None
            if _is_valid_atoms(obj):
                return obj, None
            tried_messages.append(f"{fmt}: empty Atoms")
        except Exception as e:
            tried_messages.append(f"{fmt}: {_safe_error_message(e)}")
    return None, " | ".join(tried_messages)


def _parse_with_strategy(structure_path: str, fmt: str, normalized_text: str = None):
    attempts = []

    def record(label, detail=None):
        if detail:
            attempts.append(f"{label}: {detail}")
        else:
            attempts.append(label)

    if fmt == "stru" and normalized_text:
        try:
            obj = _quick_parse_stru_to_atoms(normalized_text, structure_path)
            if _is_valid_atoms(obj):
                return obj, attempts
        except Exception as e:
            record("quick_stru_parser", _safe_error_message(e))

    if fmt == "poscar" and normalized_text:
        try:
            obj = _quick_parse_poscar_to_atoms(normalized_text, structure_path)
            if _is_valid_atoms(obj):
                return obj, attempts
        except Exception as e:
            record("quick_poscar_parser", _safe_error_message(e))

    if fmt == "poscar":
        for reader_name, ase_fmt in [("ase", None), ("ase:vasp", "vasp")]:
            obj, err = _try_ase(structure_path, ase_fmt)
            if obj is not None:
                return obj, attempts
            record(reader_name, err)
        obj, err = _try_pymatgen(structure_path)
        if obj is not None:
            return obj, attempts
        record("pymatgen", err)
        obj, err = _try_dpdata(structure_path, fmt_hints=['vasp/poscar', 'vasp/contcar'])
        if obj is not None:
            return obj, attempts
        record("dpdata", err)
        return None, attempts

    if fmt == "cif":
        for reader_name, ase_fmt in [("ase", None), ("ase:cif", "cif")]:
            obj, err = _try_ase(structure_path, ase_fmt)
            if obj is not None:
                return obj, attempts
            record(reader_name, err)
        obj, err = _try_pymatgen(structure_path)
        if obj is not None:
            return obj, attempts
        record("pymatgen", err)
        obj, err = _try_dpdata(structure_path)
        if obj is not None:
            return obj, attempts
        record("dpdata", err)
        return None, attempts

    if fmt == "xyz":
        obj, err = _try_ase(structure_path)
        if obj is not None:
            return obj, attempts
        record("ase", err)
        try:
            obj = _read_xyz_to_atoms(structure_path)
            if obj is not None:
                return obj, attempts
            record("custom_xyz", "custom xyz parser returned None")
        except Exception as e:
            record("custom_xyz", _safe_error_message(e))
        obj, err = _try_dpdata(structure_path, fmt_hints=['extxyz'])
        if obj is not None:
            return obj, attempts
        record("dpdata", err)
        return None, attempts

    if fmt == "stru":
        for reader_name, ase_fmt in [("ase", None), ("ase:abacus", "abacus")]:
            obj, err = _try_ase(structure_path, ase_fmt)
            if obj is not None:
                return obj, attempts
            record(reader_name, err)
        obj, err = _try_pymatgen(structure_path)
        if obj is not None:
            return obj, attempts
        record("pymatgen", err)
        obj, err = _try_dpdata(structure_path, fmt_hints=['abacus/stru'])
        if obj is not None:
            return obj, attempts
        record("dpdata", err)
        return None, attempts

    obj, err = _try_ase(structure_path)
    if obj is not None:
        return obj, attempts
    record("ase", err)
    obj, err = _try_ase(structure_path, "abacus")
    if obj is not None:
        return obj, attempts
    record("ase:abacus", err)
    obj, err = _try_pymatgen(structure_path)
    if obj is not None:
        return obj, attempts
    record("pymatgen", err)
    obj, err = _try_dpdata(structure_path)
    if obj is not None:
        return obj, attempts
    record("dpdata", err)

    if Path(structure_path).suffix.lower() == ".xyz":
        try:
            obj = _read_xyz_to_atoms(structure_path)
            if obj is not None:
                return obj, attempts
            record("custom_xyz", "custom xyz parser returned None")
        except Exception as e:
            record("custom_xyz", _safe_error_message(e))

    return None, attempts


def _temp_suffix_for_format(path: Path, fmt: str) -> str:
    if fmt == "poscar":
        return ".vasp"
    if fmt == "stru":
        return ".stru"
    if fmt == "cif":
        return ".cif"
    if fmt == "xyz":
        return ".xyz"
    return path.suffix or ".tmp"


def read_structure(structure_path, check_info=True, vacuum_detect_thr=6.0, cubic_min_length=9.8, symprec_decimal=2):
    """
    统一结构读取入口：先识别格式，再做轻量规范化，最后解析为 ASE Atoms。
    支持 STRU / POSCAR / CIF / XYZ 等常见格式，并尽量保持原有 read_structure 接口不变。

    Returns:
        tuple[ase.Atoms, dict]
    """
    if not os.path.exists(structure_path):
        raise FileNotFoundError(f"Structure file not found: {structure_path}")

    path = Path(structure_path)
    is_dir = path.is_dir()

    raw_text = _read_text_safely(path) if not is_dir else None
    if raw_text is not None and _looks_like_suggestion_json(path, raw_text):
        candidates = [str(p.name) for p in _candidate_structure_paths_from_suggestion(path) if p.exists()]
        hint = f"；可尝试改用同目录结构文件: {candidates}" if candidates else ""
        raise ValueError(f"传入的是建议参数 JSON，而不是结构文件: {path.name}{hint}")
    fmt = _detect_structure_format(path, raw_text or "")
    normalized_text = None
    effective_path = structure_path
    temp_path = None
    normalization_actions = []

    try:
        if raw_text is not None and fmt in {"stru", "poscar", "cif", "xyz"}:
            normalized_text = _normalize_structure_text(fmt, raw_text)
            if normalized_text != raw_text:
                fd, temp_path = tempfile.mkstemp(suffix=_temp_suffix_for_format(path, fmt), prefix=f"normalized_{fmt}_")
                os.close(fd)
                Path(temp_path).write_text(normalized_text, encoding="utf-8")
                effective_path = temp_path
                normalization_actions.append(f"text_normalized:{fmt}")

        stru_ase_atoms, attempts = _parse_with_strategy(effective_path, fmt, normalized_text=normalized_text)
        if not _is_valid_atoms(stru_ase_atoms):
            attempt_msg = ", ".join(attempts) if attempts else "none"
            raise RuntimeError(
                f"无法读取结构文件。检测格式: {fmt or 'unknown'}。"
                f"详细尝试结果: {attempt_msg}。"
                "请检查文件内容是否完整、格式是否匹配，或是否存在无法自动修复的语义缺失。"
            )

        if normalization_actions:
            print(f"Notice: 结构文件已在读取前自动规范化 ({'; '.join(normalization_actions)})。")

        stru_info = {}
        if check_info:
            try:
                stru_info = get_structure_info(
                    stru_ase_atoms,
                    vacuum_detect_thr=vacuum_detect_thr,
                    cubic_min_length=cubic_min_length,
                    symprec_decimal=symprec_decimal
                )
            except Exception as e:
                print(f"Warning: 结构类型自动识别失败: {e}")

        return stru_ase_atoms, stru_info

    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception:
                pass


def get_atoms_detail(atoms, return_coords=True):
    """
    获取 Atoms 对象的完整详细信息，并采用紧凑的 SoA (Structure of Arrays) 格式以优化 Token 消耗。
    """
    formula = atoms.get_chemical_formula()
    natoms = len(atoms)
    pbc = atoms.get_pbc().tolist()
    cell = atoms.get_cell().tolist()
    symbols = atoms.get_chemical_symbols()

    result = {
        "formula": formula,
        "natoms": natoms,
        "cell": cell,
        "pbc": pbc,
        "elements": symbols,
    }

    if return_coords:
        is_periodic = any(pbc)
        try:
            vol = atoms.get_volume()
        except Exception:
            vol = 0.0

        if is_periodic and vol > 1e-3:
            coords_type = "fractional"
            coords = atoms.get_scaled_positions().tolist()
        else:
            coords_type = "cartesian"
            coords = atoms.get_positions().tolist()

        result["coords_type"] = coords_type
        result["coords"] = coords

    return result


def transfer_associated_suggestion(input_stru_path: str, output_stru_path: str):
    """
    当结构文件被重命名或处理产生新文件时，尝试将关联的输入建议文件(_inputs_suggest.json)也同步复制一份。
    """
    try:
        input_abs = Path(input_stru_path).absolute()
        output_abs = Path(output_stru_path).absolute()

        input_base = str(input_abs.parent / input_abs.stem)
        candidates = [input_base + "_inputs_suggest.json"]

        if input_abs.stem.endswith("_checked"):
            stripped_base = str(input_abs.parent / input_abs.stem[:-8])
            candidates.append(stripped_base + "_inputs_suggest.json")

        src_suggestion = None
        for cand in candidates:
            if os.path.exists(cand):
                src_suggestion = cand
                break

        if src_suggestion:
            output_base = str(output_abs.parent / output_abs.stem)
            dst_suggestion = output_base + "_inputs_suggest.json"
            shutil.copy2(src_suggestion, dst_suggestion)
            print(f"已自动传递结构建议参数文件: {Path(src_suggestion).name} -> {Path(dst_suggestion).name}")

    except Exception as e:
        print(f"Warning: 尝试传递结构建议参数文件时失败: {e}")
