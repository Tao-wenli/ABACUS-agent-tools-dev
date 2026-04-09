from __future__ import annotations

import os
import re
import shutil
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


# 运行时优先级按 ABACUS 官方语义对齐：
# 1) gamma_only=1 时，KPT 会被覆盖
# 2) kspacing>0 时，KPT 文件不再是运行时真源
# 3) 只有在前两者都未启用时，显式 KPT / k_points 才真正决定运行
KPT_RUNTIME_PRIORITY = ("gamma_only", "kspacing", "k_points", "kpt_file", "keep_existing")

_FLOAT_RE = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")
_INT3_TEXT_PATTERNS = [
    re.compile(r"^\s*\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]\s*$"),
    re.compile(r"^\s*(\d+)\s*[xX×*]\s*(\d+)\s*[xX×*]\s*(\d+)\s*$"),
    re.compile(r"^\s*(\d+)\s+(\d+)\s+(\d+)\s*$"),
]

# 常见关键词块的起始词，用于停止 STRU 段解析
_STRU_SECTION_HEADERS = {
    "ATOMIC_SPECIES",
    "NUMERICAL_ORBITAL",
    "NUMERICAL_DESCRIPTOR",
    "LATTICE_CONSTANT",
    "LATTICE_VECTORS",
    "LATTICE_PARAMETERS",
    "ATOMIC_POSITIONS",
    "PAW_FILES",
    "ABFS_ORBITAL",
}


def _is_nonempty(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    return True


def _is_blank_or_comment(line: str) -> bool:
    stripped = line.strip()
    return (not stripped) or stripped.startswith("#") or stripped.startswith("//")


def _strip_inline_comment(line: str) -> str:
    # ABACUS 文档示例中常见 // 注释
    text = line.split("//", 1)[0]
    text = text.split("#", 1)[0]
    return text.strip()


def _next_nonempty_line(lines: Sequence[str], start_idx: int) -> Tuple[Optional[int], Optional[str]]:
    for j in range(start_idx, len(lines)):
        stripped = _strip_inline_comment(lines[j])
        if stripped:
            return j, stripped
    return None, None


def _normalize_path(value: Any) -> str:
    if not _is_nonempty(value):
        raise ValueError("kpt_file 不能为空")
    return str(value).strip()


def normalize_gamma_only(value: Any) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, np.integer)):
        val = int(value)
    elif isinstance(value, str):
        text = value.strip().lower()
        if text in {"true", "t", "yes", "y"}:
            val = 1
        elif text in {"false", "f", "no", "n"}:
            val = 0
        else:
            val = int(text)
    else:
        raise ValueError("gamma_only 需为 0 或 1")

    if val not in (0, 1):
        raise ValueError("gamma_only 需为 0 或 1")
    return val


def normalize_kspacing(value: Any) -> List[float]:
    """将 kspacing 规范化为长度为 3 的浮点列表。0 视为未启用。"""
    if isinstance(value, (int, float)):
        val = float(value)
        if val < 0:
            raise ValueError("kspacing 不能为负数")
        return [val, val, val]

    if isinstance(value, str):
        tokens = [tok for tok in re.split(r"[\s,;]+", value.strip()) if tok]
        if len(tokens) == 1:
            return normalize_kspacing(float(tokens[0]))
        if len(tokens) == 3:
            values = [float(tok) for tok in tokens]
            if any(v < 0 for v in values):
                raise ValueError("kspacing 三个方向的值不能为负数")
            return values
        raise ValueError("kspacing 字符串需为 1 个或 3 个数值")

    if isinstance(value, (list, tuple)):
        if len(value) == 1:
            return normalize_kspacing(value[0])
        if len(value) == 3:
            values = [float(x) for x in value]
            if any(v < 0 for v in values):
                raise ValueError("kspacing 三个方向的值不能为负数")
            return values
        raise ValueError("kspacing 需为标量或长度为 1/3 的列表")

    raise ValueError("kspacing 参数类型不合法")


def _extract_k_points_from_text(text: str) -> Optional[List[int]]:
    for pattern in _INT3_TEXT_PATTERNS:
        m = pattern.match(text)
        if m:
            return [int(m.group(1)), int(m.group(2)), int(m.group(3))]
    return None


def normalize_k_points(value: Any) -> List[int]:
    """将显式 K 点网格规范化为长度为 3 的整数列表。"""
    if isinstance(value, dict):
        if "grid" in value:
            return normalize_k_points(value["grid"])
        raise ValueError("k_points 字典输入需包含 grid 字段")

    if isinstance(value, str):
        parsed = _extract_k_points_from_text(value.strip())
        if parsed is None:
            normalized = (
                value.strip()
                .replace("×", "x")
                .replace("*", "x")
                .replace(",", " ")
                .replace("X", "x")
            )
            if "x" in normalized:
                tokens = [tok for tok in re.split(r"[x\s]+", normalized) if tok]
            else:
                tokens = [tok for tok in normalized.split() if tok]
        else:
            tokens = parsed
    elif isinstance(value, (list, tuple)):
        tokens = list(value)
    else:
        raise ValueError("k_points 参数类型不合法，应为字符串、字典或长度为 3 的列表/元组")

    if len(tokens) != 3:
        raise ValueError("k_points 需要明确提供 3 个整数，例如 [2, 1, 1] 或 '2x1x1'")

    points = [int(tok) for tok in tokens]
    if any(v <= 0 for v in points):
        raise ValueError("k_points 三个方向的值都必须为正整数")
    return points


def format_kspacing(values: Iterable[float]) -> str:
    return " ".join(f"{float(v):.6g}" for v in values)


def _append_conflict(conflicts: List[str], message: str) -> None:
    if message not in conflicts:
        conflicts.append(message)


def resolve_kpt_policy(
    user_args: Optional[Dict[str, Any]] = None,
    extra_input: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    统一解析 K 点相关输入，返回最终策略。

    按 ABACUS 运行时优先级：
    gamma_only=1 > kspacing>0 > k_points > kpt_file > keep_existing
    """
    merged: Dict[str, Any] = {}
    sources: Dict[str, str] = {}
    conflicts: List[str] = []

    if isinstance(extra_input, dict):
        for key in ("kspacing", "gamma_only", "k_points", "kpt_file"):
            if key in extra_input and extra_input[key] is not None:
                merged[key] = extra_input[key]
                sources[key] = "extra_input"

    if isinstance(user_args, dict):
        for key in ("kspacing", "gamma_only", "k_points", "kpt_file"):
            if key in user_args and user_args.get(key) is not None:
                merged[key] = user_args.get(key)
                sources[key] = "user_args"

    normalized: Dict[str, Any] = {}

    if "gamma_only" in merged:
        normalized["gamma_only"] = normalize_gamma_only(merged["gamma_only"])

    if "kspacing" in merged:
        normalized["kspacing"] = normalize_kspacing(merged["kspacing"])

    if "k_points" in merged:
        normalized["k_points"] = normalize_k_points(merged["k_points"])

    if "kpt_file" in merged and _is_nonempty(merged["kpt_file"]):
        normalized["kpt_file"] = _normalize_path(merged["kpt_file"])

    # 1) gamma_only 最高优先
    if normalized.get("gamma_only") == 1:
        if "kspacing" in normalized and any(v > 0 for v in normalized["kspacing"]):
            _append_conflict(conflicts, "检测到 gamma_only=1 与 kspacing>0 同时存在；按 ABACUS 规则，最终采用 gamma_only=1。")
        if "k_points" in normalized:
            _append_conflict(conflicts, "检测到 gamma_only=1 与显式 k_points 同时存在；按 ABACUS 规则，KPT 将被 gamma_only 覆盖。")
        if "kpt_file" in normalized:
            _append_conflict(conflicts, "检测到 gamma_only=1 与外部 KPT 文件同时存在；按 ABACUS 规则，KPT 将被 gamma_only 覆盖。")
        return {
            "strategy": "gamma_only",
            "gamma_only": 1,
            "priority": list(KPT_RUNTIME_PRIORITY),
            "sources": sources,
            "conflicts": conflicts,
            "runtime_source": "INPUT.gamma_only",
            "should_materialize_kpt": True,
            "kpt_role": "mirror",
        }

    # 2) kspacing 次高优先，仅当 > 0 时生效
    if "kspacing" in normalized and any(v > 0 for v in normalized["kspacing"]):
        if "k_points" in normalized:
            _append_conflict(conflicts, "检测到 kspacing>0 与显式 k_points 同时存在；按 ABACUS 规则，运行时优先采用 kspacing。")
        if "kpt_file" in normalized:
            _append_conflict(conflicts, "检测到 kspacing>0 与外部 KPT 文件同时存在；按 ABACUS 规则，运行时优先采用 kspacing。")
        return {
            "strategy": "kspacing",
            "kspacing": normalized["kspacing"],
            "priority": list(KPT_RUNTIME_PRIORITY),
            "sources": sources,
            "conflicts": conflicts,
            "runtime_source": "INPUT.kspacing",
            # 为了让进入后续性质工具的是一套完整输入，这里仍然落一个 KPT 镜像文件
            "should_materialize_kpt": True,
            "kpt_role": "mirror",
        }

    # 3) 前两者未启用时，才真的由显式 KPT 决定运行
    if "k_points" in normalized:
        return {
            "strategy": "k_points",
            "k_points": normalized["k_points"],
            "priority": list(KPT_RUNTIME_PRIORITY),
            "sources": sources,
            "conflicts": conflicts,
            "runtime_source": "KPT.explicit_mesh",
            "should_materialize_kpt": True,
            "kpt_role": "runtime_input",
        }

    if "kpt_file" in normalized:
        return {
            "strategy": "kpt_file",
            "kpt_file": normalized["kpt_file"],
            "priority": list(KPT_RUNTIME_PRIORITY),
            "sources": sources,
            "conflicts": conflicts,
            "runtime_source": "KPT.external_file",
            "should_materialize_kpt": True,
            "kpt_role": "runtime_input",
        }

    return {
        "strategy": "keep_existing",
        "priority": list(KPT_RUNTIME_PRIORITY),
        "sources": sources,
        "conflicts": conflicts,
        "runtime_source": "prepare_existing",
        "should_materialize_kpt": False,
        "kpt_role": "existing",
    }


def sanitize_extra_input_for_prepare(extra_input: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """
    清理传给 abacus_prepare 的 extra_input。
    - 去掉非 ABACUS 原生关键词：kpt_file / k_points
    - 保留 gamma_only / kspacing，由 ABACUS 原生 INPUT 逻辑接管
    """
    clean = dict(extra_input or {})
    clean.pop("kpt_file", None)
    clean.pop("k_points", None)
    return clean


def _extract_float_from_line(line: str) -> List[float]:
    return [float(x) for x in _FLOAT_RE.findall(_strip_inline_comment(line))]


def _parse_input_keywords(input_path: Path) -> Dict[str, str]:
    result: Dict[str, str] = {}
    if not input_path.exists():
        return result
    with open(input_path, "r", encoding="utf-8") as f:
        for raw in f:
            line = _strip_inline_comment(raw)
            if not line:
                continue
            parts = line.split()
            if not parts:
                continue
            key = parts[0].lower()
            if len(parts) > 1:
                result[key] = " ".join(parts[1:])
            else:
                result[key] = ""
    return result


def _section_block(lines: Sequence[str], header: str) -> Tuple[Optional[int], List[str]]:
    header = header.upper()
    for i, raw in enumerate(lines):
        stripped = _strip_inline_comment(raw)
        if stripped.upper() == header:
            block: List[str] = []
            j = i + 1
            while j < len(lines):
                nxt = _strip_inline_comment(lines[j])
                if nxt.upper() in _STRU_SECTION_HEADERS:
                    break
                if nxt:
                    block.append(nxt)
                j += 1
            return i, block
    return None, []


def _latvec_from_latname(latname: str, params: Sequence[float]) -> np.ndarray:
    name = latname.lower().strip().strip('"').strip("'")

    if name == "sc":
        return np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    if name == "fcc":
        return np.array([[-0.5, 0.0, 0.5], [0.0, 0.5, 0.5], [-0.5, 0.5, 0.0]], dtype=float)
    if name == "bcc":
        return np.array([[0.5, 0.5, 0.5], [-0.5, 0.5, 0.5], [-0.5, -0.5, 0.5]], dtype=float)
    if name == "hexagonal":
        if len(params) != 1:
            raise RuntimeError("latname=hexagonal 需要 1 个 LATTICE_PARAMETERS 参数 c/a")
        x = float(params[0])
        return np.array([[1.0, 0.0, 0.0], [-0.5, np.sqrt(3) / 2, 0.0], [0.0, 0.0, x]], dtype=float)
    if name == "st":
        if len(params) != 1:
            raise RuntimeError("latname=st 需要 1 个 LATTICE_PARAMETERS 参数 c/a")
        x = float(params[0])
        return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, x]], dtype=float)
    if name == "so":
        if len(params) != 2:
            raise RuntimeError("latname=so 需要 2 个 LATTICE_PARAMETERS 参数 b/a 和 c/a")
        x, y = map(float, params[:2])
        return np.array([[1.0, 0.0, 0.0], [0.0, x, 0.0], [0.0, 0.0, y]], dtype=float)

    raise RuntimeError(f"当前 kpt_logic 暂未支持 latname={latname!r} 自动生成晶格向量")


def _parse_lattice_from_stru(stru_path: Path, input_path: Optional[Path] = None) -> np.ndarray:
    lattice_constant: Optional[float] = None
    lattice_vectors: Optional[np.ndarray] = None

    with open(stru_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    # LATTICE_CONSTANT：支持同行 / 下一行
    _, lattice_constant_block = _section_block(lines, "LATTICE_CONSTANT")
    if lattice_constant_block:
        nums = _extract_float_from_line(lattice_constant_block[0])
        if nums:
            lattice_constant = float(nums[0])

    # LATTICE_VECTORS：支持空行 / 注释
    _, latvec_block = _section_block(lines, "LATTICE_VECTORS")
    if len(latvec_block) >= 3:
        vecs: List[List[float]] = []
        for line in latvec_block:
            nums = _extract_float_from_line(line)
            if len(nums) >= 3:
                vecs.append(nums[:3])
            if len(vecs) == 3:
                break
        if len(vecs) == 3:
            lattice_vectors = np.array(vecs, dtype=float)

    if lattice_constant is None:
        raise RuntimeError("未能从 STRU 解析到 LATTICE_CONSTANT")

    if lattice_vectors is None:
        # 支持 latname + LATTICE_PARAMETERS 的情形
        input_keywords = _parse_input_keywords(input_path) if input_path else {}
        latname = input_keywords.get("latname", "").strip()
        _, latparam_block = _section_block(lines, "LATTICE_PARAMETERS")
        latparams: List[float] = []
        if latparam_block:
            latparams = _extract_float_from_line(latparam_block[0])
        if latname:
            lattice_vectors = _latvec_from_latname(latname, latparams)
        else:
            raise RuntimeError("未能从 STRU 解析到晶格向量：既没有 LATTICE_VECTORS，也未在 INPUT 中检测到 latname")

    a = np.array(lattice_vectors, dtype=float) * float(lattice_constant)
    vol = np.linalg.det(a)
    if abs(vol) < 1e-12:
        raise RuntimeError("晶格体积接近零，STRU 可能不合法")
    return a


def reciprocal_norms_from_stru(stru_path: Path, input_path: Optional[Path] = None) -> List[float]:
    a = _parse_lattice_from_stru(stru_path, input_path=input_path)
    bmat = 2 * np.pi * np.linalg.inv(a).T
    return [float(np.linalg.norm(bmat[i])) for i in range(3)]


def kgrid_from_kspacing(stru_path: Path, kspacing: Iterable[float], input_path: Optional[Path] = None) -> Dict[str, Any]:
    ksp = normalize_kspacing(list(kspacing))
    if not any(v > 0 for v in ksp):
        raise ValueError("kspacing 未启用，无法据此换算 K 点网格")
    b_norms = reciprocal_norms_from_stru(stru_path, input_path=input_path)
    nk = [max(1, int(abs(b_norms[i]) / ksp[i]) + 1) for i in range(3)]
    return {
        "grid": nk,
        "b_norms": b_norms,
        "kspacing": ksp,
    }


def build_gamma_centered_kpt_lines(
    grid: Iterable[int],
    shifts: Iterable[float] = (0, 0, 0),
    mode: str = "Gamma",
) -> List[str]:
    nk = normalize_k_points(list(grid))
    shift_vals = list(shifts)
    if len(shift_vals) != 3:
        raise ValueError("KPT shift 需为 3 个数")
    shift_str = " ".join(f"{float(v):.6g}" for v in shift_vals)
    return [
        "K_POINTS",
        "0",
        mode,
        f"{nk[0]} {nk[1]} {nk[2]} {shift_str}",
    ]


def write_gamma_centered_kpt(kpt_path: Path, grid: Iterable[int], shifts: Iterable[float] = (0, 0, 0), mode: str = "Gamma") -> None:
    lines = build_gamma_centered_kpt_lines(grid, shifts=shifts, mode=mode)
    with open(kpt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _format_input_atom(value: Any) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _format_input_value(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return " ".join(_format_input_atom(v) for v in value)
    return _format_input_atom(value)


def update_input_keywords(
    input_path: Path,
    set_values: Optional[Dict[str, Any]] = None,
    remove_keys: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """
    对 INPUT 文件做轻量级关键词更新：
    - remove_keys：移除关键词
    - set_values：若已存在则覆盖首行，否则追加到文件尾
    """
    if not input_path.exists():
        return {"updated": False, "reason": "INPUT 不存在"}

    set_values = dict(set_values or {})
    remove_keys_lower = {str(k).lower() for k in (remove_keys or [])}
    set_values_lower = {str(k).lower(): v for k, v in set_values.items()}

    with open(input_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    out_lines: List[str] = []
    written_keys = set()

    for line in lines:
        stripped = _strip_inline_comment(line)
        if not stripped:
            out_lines.append(line)
            continue

        parts = stripped.split()
        key = parts[0].lower()
        if key in remove_keys_lower:
            continue

        if key in set_values_lower:
            if key not in written_keys:
                out_lines.append(f"{parts[0]} {_format_input_value(set_values_lower[key])}\n")
                written_keys.add(key)
            continue

        out_lines.append(line)

    for key_lower, value in set_values_lower.items():
        if key_lower not in written_keys:
            out_lines.append(f"{key_lower} {_format_input_value(value)}\n")
            written_keys.add(key_lower)

    with open(input_path, "w", encoding="utf-8") as f:
        f.writelines(out_lines)

    return {
        "updated": True,
        "written_keys": sorted(written_keys),
        "removed_keys": sorted(remove_keys_lower),
    }


def apply_kpt_policy(abacus_inputs_dir: str, policy: Dict[str, Any]) -> Dict[str, Any]:
    """
    将统一解析后的 KPT 策略落到输入目录中。

    设计原则：
    1) 运行时优先级遵循 ABACUS：gamma_only / kspacing 优先于显式 KPT
    2) 为了让后续性质工具读到的是一套完整输入，必要时仍会落一个与运行逻辑一致的 KPT 镜像
    3) INPUT 与 KPT 始终保持自洽
    """
    task_dir = Path(abacus_inputs_dir).absolute()
    if not task_dir.exists():
        raise FileNotFoundError(f"未找到 ABACUS 输入目录：{task_dir}")

    kpt_path = task_dir / "KPT"
    input_path = task_dir / "INPUT"
    stru_path = task_dir / "STRU"
    strategy = policy.get("strategy", "keep_existing")

    report: Dict[str, Any] = {
        "strategy": strategy,
        "runtime_source": policy.get("runtime_source"),
        "kpt_role": policy.get("kpt_role"),
        "kpt_path": str(kpt_path),
        "input_path": str(input_path),
        "priority": policy.get("priority", list(KPT_RUNTIME_PRIORITY)),
        "conflicts": list(policy.get("conflicts", [])),
    }

    if strategy == "keep_existing":
        report["message"] = "未检测到新的 K 点显式需求，保留 prepare 阶段已有的 KPT/INPUT 设置。"
        return report

    if strategy == "kpt_file":
        source_path = Path(policy["kpt_file"]).expanduser()
        if not source_path.is_absolute():
            source_path = (Path(os.getcwd()) / source_path).resolve()
        if not source_path.exists():
            raise FileNotFoundError(f"用户指定的 KPT 文件不存在：{source_path}")
        shutil.copyfile(source_path, kpt_path)
        input_update = update_input_keywords(
            input_path,
            set_values={"gamma_only": 0},
            remove_keys={"kspacing"},
        )
        report.update(
            {
                "source_kpt_file": str(source_path),
                "input_update": input_update,
                "message": "已采用用户上传/指定的 KPT 文件作为运行输入，并关闭 gamma_only / 移除 kspacing。",
            }
        )
        return report

    if strategy == "k_points":
        grid = normalize_k_points(policy["k_points"])
        write_gamma_centered_kpt(kpt_path, grid)
        input_update = update_input_keywords(
            input_path,
            set_values={"gamma_only": 0},
            remove_keys={"kspacing"},
        )
        report.update(
            {
                "grid": grid,
                "input_update": input_update,
                "message": "已根据显式 k_points 生成运行用 KPT，并关闭 gamma_only / 移除 kspacing。",
            }
        )
        return report

    if strategy == "gamma_only":
        grid = [1, 1, 1]
        if policy.get("should_materialize_kpt", True):
            write_gamma_centered_kpt(kpt_path, grid)
        input_update = update_input_keywords(
            input_path,
            set_values={"gamma_only": 1},
            remove_keys={"kspacing"},
        )
        report.update(
            {
                "grid": grid,
                "input_update": input_update,
                "message": "已按 gamma_only=1 规范化输入；KPT 仅作为与运行逻辑一致的镜像文件。",
            }
        )
        return report

    if strategy == "kspacing":
        if not stru_path.exists():
            raise FileNotFoundError(f"未找到 STRU 文件：{stru_path}")
        kspacing_info = kgrid_from_kspacing(stru_path, policy["kspacing"], input_path=input_path)
        if policy.get("should_materialize_kpt", True):
            write_gamma_centered_kpt(kpt_path, kspacing_info["grid"])
        input_update = update_input_keywords(
            input_path,
            set_values={
                "kspacing": kspacing_info["kspacing"],
                "gamma_only": 0,
            },
            remove_keys=set(),
        )
        report.update(
            {
                "grid": kspacing_info["grid"],
                "kspacing": kspacing_info["kspacing"],
                "b_norms": kspacing_info["b_norms"],
                "input_update": input_update,
                "message": "已按 kspacing 规范化输入；运行时以 INPUT.kspacing 为准，KPT 仅作为对应网格的镜像文件。",
            }
        )
        return report

    raise ValueError(f"不支持的 KPT 策略：{strategy}")
