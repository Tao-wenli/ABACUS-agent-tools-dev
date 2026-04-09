from __future__ import annotations

from adam_community.tool import Tool

import argparse
import ast
import glob
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri

from utils.env_setting import setting_abacus_calc_env
from utils.path_registry import register_path

try:
    from scipy.interpolate import griddata  # type: ignore
except Exception:
    griddata = None

try:
    from scipy.spatial import Voronoi  # type: ignore
except Exception:
    Voronoi = None


class abacus_worker_magnetism_pyatb(Tool, calltype="python"):
    """
    ABACUS + pyatb 磁性 / 交错磁候选分析 L2 计算内核。

    设计原则：
    1) 本工具只消费已经准备好的 ABACUS 输入目录（INPUT/STRU/KPT/赝势/轨道等）。
    2) 若未显式提供 abacus_inputs_dir，会尝试在当前目录自动发现最近生成的 prepare 目录。
    3) 先运行 ABACUS SCF，再从 abacus.json / mulliken.txt / running*.log 提取磁性摘要。
    4) 若存在 HR/SR 矩阵，则自动调用 pyatb 生成二维 k 面上的 spin splitting 图。
    5) 对“交错磁”仅输出候选报告，不做过强的绝对判定。

    Args:
        abacus_inputs_dir (str, optional): 已准备好的 ABACUS 输入目录。
        abacus_outputs_dir (str, optional): 已有 SCF 输出目录；提供后可直接复用结果做磁矩总结和 spin splitting。
        note (str, optional): 任务备注，默认 magnetism。
        n_cpu (int, optional): ABACUS CPU 核数，默认 6。
        n_gpu (int, optional): GPU 卡数，默认 1。
        mpi_mode (0|1, optional): 是否启用 MPI，默认 1。
        pyatb_n_cpu (int, optional): pyatb 核数，默认同 n_cpu。
        allow_oversubscribe (0|1, optional): 是否允许 oversubscribe，默认 0。
        auto_downscale (0|1, optional): 是否按可用 slots 自动降配，默认 1。
        overwrite_workdir (0|1, optional): 是否覆盖已有工作目录，默认 1。
        reuse_existing_scf (0|1, optional): 若已有 SCF 输出，是否跳过重算，默认 1。

        site_magmoms (str, optional): 按原子设置初始磁矩。建议传 "[3,-3,0,0]" 或 "3,-3,0,0" 这样的字符串，工具内部会自动解析为数值列表。
        nspin (int, optional): 若提供，则写回 INPUT；磁性体系一般应为 2。
        soc (0|1, optional): 若提供，则写回 INPUT 中 lspinorb。
        force_collinear (0|1, optional): 默认 1；将 noncolin 设为 0。

        kmesh_2d (str, optional): pyatb 二维采样网格，默认 "51 51 1"。
        band_index (int, optional): 手动指定要绘制的 band 索引（0-based）。
        auto_select_band (0|1, optional): 是否自动选取最靠近费米能的 band，默认 1。
        band_offset (int, optional): 在自动选带基础上偏移几条带，默认 0。
        fermi_energy_ev (float, optional): 手动指定费米能（eV）。
        plot_mode (str, optional): "grid" 或 "tricontourf"，默认 "tricontourf"。
        max_kpoint_num (int, optional): pyatb 输入的 max_kpoint_num，默认 8000。

        total_mag_tol (float, optional): 判断补偿磁性的总磁矩阈值，默认 1e-3。
        min_abs_mag (float, optional): 判断存在局域磁性的绝对磁矩阈值，默认 0.1。
        split_threshold_ev (float, optional): 判断明显自旋劈裂的阈值，默认 1e-3 eV。

    Raises:
        FileNotFoundError: 缺少输入目录或必要文件。
        RuntimeError: ABACUS / pyatb 执行失败，或关键后处理文件缺失。
    """

    DISPLAY_NAME = "ABACUS_磁性与交错磁候选_pyatb_L2计算内核"
    CONDA_ENV = "abacus-env"
    NETWORK = False
    collection_name = "ABACUS"
    PARTITION = "gpu"
    CPU = 6
    GPU = 1
    MEM_PER_CPU = 4000
    SIF = "abacus:1.0.5"
    LEVEL = 2

    # ---------------- basic helpers ----------------
    def _run(self, cmd: str, cwd: Path, env: Optional[Dict[str, str]] = None) -> Tuple[int, str, str]:
        p = subprocess.run(
            cmd,
            cwd=str(cwd),
            shell=True,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        return p.returncode, p.stdout, p.stderr

    def _copy_inputs_dir(self, src: Path, dst: Path):
        ignore = shutil.ignore_patterns("OUT.*", "*.log", "*.png", "*.pdf", "__pycache__")
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst, dirs_exist_ok=True, ignore=ignore)

    def _detect_slots(self) -> int:
        keys = [
            "PRRTE_SLOT_COUNT",
            "OMPI_UNIVERSE_SIZE",
            "SLURM_CPUS_PER_TASK",
            "SLURM_CPUS_ON_NODE",
            "PBS_NP",
            "NSLOTS",
        ]
        for k in keys:
            v = os.environ.get(k)
            if v and str(v).strip().isdigit():
                n = int(v)
                if n > 0:
                    return n
        return max(1, os.cpu_count() or 1)

    def _mpirun_cmd(self, n_cpu: int, allow_oversubscribe: bool, slots: int) -> str:
        extra = ""
        if allow_oversubscribe and n_cpu > slots:
            extra = " --oversubscribe --map-by :OVERSUBSCRIBE"
        return f"mpirun{extra} -np {n_cpu}"

    def _safe_rel(self, path: Path, cwd: Path) -> str:
        return os.path.relpath(str(path), str(cwd))

    # ---------------- input / STRU helpers ----------------
    def _set_input_value(self, input_path: Path, key: str, value: Any):
        lines = input_path.read_text(encoding="utf-8", errors="ignore").splitlines(True)
        pat = re.compile(rf"^\s*{re.escape(key)}\s+.*$", re.I)
        hit = False
        for i, ln in enumerate(lines):
            if pat.match(ln):
                lines[i] = f"{key:<18} {value}\n"
                hit = True
                break
        if not hit:
            if lines and not lines[-1].endswith("\n"):
                lines[-1] += "\n"
            lines.append(f"{key:<18} {value}\n")
        input_path.write_text("".join(lines), encoding="utf-8")

    def _ensure_flag_1(self, input_path: Path, key: str):
        self._set_input_value(input_path, key, 1)

    def _parse_site_magmoms(self, raw: Any) -> Optional[Any]:
        """
        支持两种输入：
        1) 完整原子序列列表，如 [0,0,3,-3]
        2) 1-based 全局索引字典，如 {3: 3.0, 4: -3.0}
        """
        if raw is None or raw == "":
            return None
        if isinstance(raw, dict):
            return {int(k): float(v) for k, v in raw.items()}
        if isinstance(raw, (list, tuple)):
            return [float(x) for x in raw]
        s = str(raw).strip()
        if not s:
            return None
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, dict):
                return {int(k): float(v) for k, v in parsed.items()}
            if isinstance(parsed, (list, tuple)):
                return [float(x) for x in parsed]
        except Exception:
            pass
        # 兼容 "3,4" 这种简单列表，但不建议用于原子级磁矩
        vals = [x for x in re.split(r"[;,\s]+", s) if x.strip()]
        try:
            return [float(x) for x in vals]
        except Exception as exc:
            raise ValueError(f"无法解析 site_magmoms: {raw}") from exc

    def _apply_site_magmoms_to_stru(self, stru_path: Path, site_magmoms: Any):
        """
        支持两种写回方式：
        1) 完整列表：长度必须等于原子总数，按原子顺序写回
        2) 字典：键为 1-based 全局原子编号，仅覆盖指定原子
        """
        raw_lines = stru_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        lines = list(raw_lines)

        pos_idx = None
        for i, ln in enumerate(lines):
            if ln.strip().upper() == "ATOMIC_POSITIONS":
                pos_idx = i
                break
        if pos_idx is None:
            raise RuntimeError("未能在 STRU 中找到 ATOMIC_POSITIONS，无法按原子写入 site_magmoms")

        i = pos_idx + 1
        while i < len(lines) and not lines[i].strip():
            i += 1
        if i >= len(lines):
            raise RuntimeError("STRU 的 ATOMIC_POSITIONS 段不完整")

        i += 1  # 跳过 Direct / Cartesian
        atom_line_indices: List[int] = []
        while i < len(lines):
            while i < len(lines) and not lines[i].strip():
                i += 1
            if i >= len(lines):
                break
            species = lines[i].strip()
            if re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", species) is None:
                break
            i += 1
            while i < len(lines) and not lines[i].strip():
                i += 1
            if i >= len(lines):
                break
            i += 1  # 跳过 species magnetism line
            while i < len(lines) and not lines[i].strip():
                i += 1
            if i >= len(lines):
                break
            try:
                nat = int(lines[i].split()[0])
            except Exception as exc:
                raise RuntimeError(f"解析 STRU 的原子个数失败，位置在第 {i+1} 行") from exc
            i += 1
            for _ in range(nat):
                while i < len(lines) and not lines[i].strip():
                    i += 1
                if i >= len(lines):
                    raise RuntimeError("STRU 中原子坐标行数量不足")
                atom_line_indices.append(i)
                i += 1

        total_atoms = len(atom_line_indices)
        if isinstance(site_magmoms, dict):
            assignments = {int(k): float(v) for k, v in site_magmoms.items()}
            for gidx in assignments:
                if gidx < 1 or gidx > total_atoms:
                    raise RuntimeError(f"site_magmoms 中的原子编号 {gidx} 超出范围，结构共有 {total_atoms} 个原子")
        else:
            if len(site_magmoms) != total_atoms:
                raise RuntimeError(
                    f"site_magmoms 长度与 STRU 原子数不一致：给定 {len(site_magmoms)}，STRU 解析到 {total_atoms}"
                )
            assignments = {i + 1: float(v) for i, v in enumerate(site_magmoms)}

        for global_idx, line_idx in enumerate(atom_line_indices, start=1):
            if global_idx not in assignments:
                continue
            mag = assignments[global_idx]
            tokens = lines[line_idx].split()
            if not tokens:
                continue
            if "mag" in tokens:
                j = len(tokens) - 1 - tokens[::-1].index("mag")
                if j + 1 < len(tokens):
                    tokens[j + 1] = f"{float(mag):.8f}"
                else:
                    tokens.extend(["mag", f"{float(mag):.8f}"])
            else:
                tokens.extend(["mag", f"{float(mag):.8f}"])
            lines[line_idx] = "  ".join(tokens)

        stru_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _parse_metrics_json(self, candidates: List[Path]) -> Dict[str, Any]:
        for p in candidates:
            if not p.exists():
                continue
            try:
                data = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
            except Exception:
                continue
            if isinstance(data, dict):
                out = dict(data)
                out["source"] = str(p)
                return out
        return {}

    def _choose_inplane_axes(self, lattice_vectors: np.ndarray) -> Tuple[int, int, int]:
        # choose two shortest real-space vectors as in-plane; the longest is vacuum candidate for slabs
        norms = [float(np.linalg.norm(v)) for v in lattice_vectors]
        order = np.argsort(norms)
        i, j = int(order[0]), int(order[1])
        k = int(order[2])
        return i, j, k

    def _reciprocal_3d(self, lattice_vectors: np.ndarray) -> np.ndarray:
        # lattice_vectors rows are a1,a2,a3 in Angstrom
        return 2.0 * np.pi * np.linalg.inv(lattice_vectors).T

    def _choose_plot_axes_from_kfrac(self, k_frac: np.ndarray) -> Tuple[int, int]:
        spreads = [float(np.ptp(k_frac[:, i])) for i in range(min(3, k_frac.shape[1]))]
        order = np.argsort(spreads)[::-1]
        i, j = int(order[0]), int(order[1])
        return i, j

    def _project_kpoints_to_plane(self, k_frac: np.ndarray, lattice_vectors: np.ndarray, axis_i: int, axis_j: int) -> Tuple[np.ndarray, np.ndarray]:
        A = np.array(lattice_vectors, dtype=float)
        B = self._reciprocal_3d(A)
        a1 = A[axis_i]
        a2 = A[axis_j]
        e1 = a1 / np.linalg.norm(a1)
        a2p = a2 - np.dot(a2, e1) * e1
        if np.linalg.norm(a2p) < 1e-10:
            raise RuntimeError("所选二维实空间基矢近共线，无法投影到二维平面")
        e2 = a2p / np.linalg.norm(a2p)
        k_cart3 = k_frac @ B.T
        kx = k_cart3 @ e1
        ky = k_cart3 @ e2
        b1 = B[:, axis_i]
        b2 = B[:, axis_j]
        b2d = np.vstack([[float(np.dot(b1, e1)), float(np.dot(b1, e2))],
                         [float(np.dot(b2, e1)), float(np.dot(b2, e2))]])
        return np.column_stack([kx, ky]), b2d

    def _read_lat0_and_vectors(self, stru_path: Path) -> Tuple[float, np.ndarray]:
        lines = stru_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        lat0 = None
        lv = []
        i = 0
        while i < len(lines):
            s = lines[i].strip().upper()
            if s == "LATTICE_CONSTANT":
                lat0 = float(lines[i + 1].split()[0])
                i += 2
                continue
            if s == "LATTICE_VECTORS":
                lv = []
                for j in range(1, 4):
                    lv.append([float(x) for x in lines[i + j].split()[:3]])
                i += 4
                continue
            i += 1
        if lat0 is None or len(lv) != 3:
            raise RuntimeError("无法从 STRU 解析 LATTICE_CONSTANT / LATTICE_VECTORS")
        return float(lat0), np.array(lv, dtype=float)

    def _find_out_dir(self, work_abacus: Path) -> Path:
        cand = work_abacus / "OUT.ABACUS"
        if cand.exists() and cand.is_dir():
            return cand
        outs = [p for p in work_abacus.glob("OUT.*") if p.is_dir()]
        if not outs:
            raise FileNotFoundError("未找到 ABACUS 输出目录（OUT.* 或 OUT.ABACUS）")
        outs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return outs[0]

    def _resolve_existing_outputs_dir(self, raw_dir: Path) -> Path:
        raw_dir = raw_dir.resolve()
        if not raw_dir.exists() or not raw_dir.is_dir():
            raise FileNotFoundError(f"abacus_outputs_dir 不存在或不可用: {raw_dir}")
        if (raw_dir / "INPUT").exists() and (raw_dir / "STRU").exists():
            return raw_dir
        for pat in ["*", "*/*"]:
            for sub in sorted(raw_dir.glob(pat)):
                if sub.is_dir() and (sub / "INPUT").exists() and (sub / "STRU").exists():
                    return sub.resolve()
        raise FileNotFoundError(f"在输出目录中未找到同时包含 INPUT 和 STRU 的目录: {raw_dir}")

    def _discover_ready_inputs_dir(self, cwd: Path) -> Optional[Path]:
        candidates: List[Tuple[int, float, Path]] = []
        for p in cwd.iterdir():
            if not p.is_dir():
                continue
            if not (p / "INPUT").exists() or not (p / "STRU").exists():
                continue
            score = 0
            name = p.name.lower()
            if "abacus_prepare_inputs" in name:
                score += 30
            if "abacus_prepare" in name:
                score += 20
            if "000000" in name:
                score += 5
            candidates.append((score, p.stat().st_mtime, p))
        for p in cwd.iterdir():
            if not p.is_dir():
                continue
            for sub in p.iterdir():
                if not sub.is_dir():
                    continue
                if not (sub / "INPUT").exists() or not (sub / "STRU").exists():
                    continue
                score = 0
                name = f"{p.name}/{sub.name}".lower()
                if "abacus_prepare_inputs" in name:
                    score += 30
                if "abacus_prepare" in name:
                    score += 20
                if sub.name == "000000":
                    score += 8
                candidates.append((score, sub.stat().st_mtime, sub))
        if not candidates:
            return None
        candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return candidates[0][2]

    # ---------------- magnetism parsers ----------------
    def _parse_occ_and_fermi(self, running_log: Path) -> Tuple[Optional[int], Optional[float]]:
        txt = running_log.read_text(encoding="utf-8", errors="ignore")
        occ = None
        m_occ = re.search(r"occupied\s+bands\s*=\s*(\d+)", txt, flags=re.I)
        if m_occ:
            occ = int(m_occ.group(1))

        fermi_ev = None
        lines = [ln for ln in txt.splitlines() if re.search(r"\bE_Fermi\b", ln)]
        if lines:
            nums = re.findall(r"[-+]?\d*\.\d+(?:[eE][-+]?\d+)?|[-+]?\d+(?:[eE][-+]?\d+)?", lines[-1])
            if nums:
                fermi_ev = float(nums[-1])
        return occ, fermi_ev

    def _parse_abacus_json(self, candidates: List[Path]) -> Dict[str, Any]:
        for p in candidates:
            if not p.exists():
                continue
            try:
                data = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
            except Exception:
                continue
            out = data.get("output") or []
            last = out[-1] if out else {}
            mags = last.get("mag") if isinstance(last.get("mag"), list) else None
            return {
                "source": str(p),
                "total_mag": last.get("total_mag"),
                "absolute_mag": last.get("absolute_mag"),
                "atom_mags": mags,
                "fermi_energy_ev": last.get("e_fermi"),
                "energy": last.get("energy"),
                "natom": (data.get("init") or {}).get("natom"),
                "elements": (data.get("init") or {}).get("element"),
            }
        return {}

    def _parse_mulliken_atom_mags(self, mulliken_path: Path) -> List[Dict[str, Any]]:
        if not mulliken_path.exists():
            return []
        txt = mulliken_path.read_text(encoding="utf-8", errors="ignore")
        pat = re.compile(
            r"Total Charge on atom:\s*(?P<elem>[A-Za-z0-9_+-]+)\s+(?P<charge>[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*\n"
            r"Total Magnetism on atom:\s*(?P=elem)\s+(?P<mag>[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)",
            flags=re.M,
        )
        rows = []
        idx = 0
        for m in pat.finditer(txt):
            rows.append(
                {
                    "index": idx,
                    "element": m.group("elem"),
                    "charge": float(m.group("charge")),
                    "mag": float(m.group("mag")),
                }
            )
            idx += 1
        return rows

    def _build_magnetic_summary(
        self,
        abacus_json_info: Dict[str, Any],
        mulliken_rows: List[Dict[str, Any]],
        total_mag_tol: float,
        min_abs_mag: float,
    ) -> Dict[str, Any]:
        total_mag = abacus_json_info.get("total_mag")
        absolute_mag = abacus_json_info.get("absolute_mag")
        atom_mags_json = abacus_json_info.get("atom_mags") or []

        if mulliken_rows:
            atom_rows = mulliken_rows
        else:
            atom_rows = []
            for i, mag in enumerate(atom_mags_json):
                atom_rows.append({"index": i, "element": None, "charge": None, "mag": float(mag)})

        magnetic_atoms = [r for r in atom_rows if abs(float(r.get("mag") or 0.0)) >= min_abs_mag]
        compensated = (
            total_mag is not None and absolute_mag is not None and abs(float(total_mag)) <= total_mag_tol and abs(float(absolute_mag)) >= min_abs_mag
        )

        return {
            "total_mag": total_mag,
            "absolute_mag": absolute_mag,
            "total_mag_tol": total_mag_tol,
            "min_abs_mag": min_abs_mag,
            "is_compensated_magnetism": compensated,
            "atom_magnetic_moments": atom_rows,
            "magnetic_atom_count": len(magnetic_atoms),
            "magnetic_atoms": magnetic_atoms,
            "fermi_energy_ev": abacus_json_info.get("fermi_energy_ev"),
            "total_energy": abacus_json_info.get("energy"),
            "abacus_json_source": abacus_json_info.get("source"),
        }

    # ---------------- pyatb / spin splitting ----------------

    def _find_matrix_files(self, *roots: Path) -> Tuple[List[Path], List[Path], Optional[Path]]:
        hr: List[Path] = []
        sr: List[Path] = []
        rr: List[Path] = []
        seen = set()
        for root in roots:
            if root is None or not Path(root).exists():
                continue
            root = Path(root)
            for pat in ["data-HR*", "data-SR*", "data-rR*", "OUT.*/data-HR*", "OUT.*/data-SR*", "OUT.*/data-rR*"]:
                for p in root.glob(pat):
                    if not p.is_file():
                        continue
                    rp = str(p.resolve())
                    if rp in seen:
                        continue
                    seen.add(rp)
                    if p.name.startswith("data-HR"):
                        hr.append(p)
                    elif p.name.startswith("data-SR"):
                        sr.append(p)
                    elif p.name.startswith("data-rR"):
                        rr.append(p)
        hr = sorted(hr, key=lambda p: p.name)
        sr = sorted(sr, key=lambda p: p.name)
        rr_file = sorted(rr, key=lambda p: p.name)[0] if rr else None
        sr0 = [p for p in sr if "SPIN0" in p.name.upper()]
        if sr0:
            sr = [sorted(sr0, key=lambda p: p.name)[0]]
        return hr, sr, rr_file

    def _write_pyatb_input(
        self,
        dst: Path,
        nspin: int,
        fermi_ev: float,
        hr_files: List[Path],
        sr_files: List[Path],
        rr_file: Optional[Path],
        lattice_vectors: np.ndarray,
        kmesh_2d: str,
        max_kpoint_num: int,
        axis_i: int,
        axis_j: int,
    ):
        hr_route = ", ".join(p.name for p in hr_files)
        sr_route = ", ".join(p.name for p in sr_files)
        rr_block = f"    rR_route                       {rr_file.name}\n" if rr_file is not None else ""
        grid_vals = [int(float(x)) for x in str(kmesh_2d).split() if str(x).strip()]
        if len(grid_vals) >= 2:
            ni, nj = grid_vals[0], grid_vals[1]
        elif len(grid_vals) == 1:
            ni = nj = grid_vals[0]
        else:
            ni = nj = 51

        # 关键修正：pyatb 的 mp_grid 对应的是 k_vect1/k_vect2/k_vect3 三个方向，
        # 不是原胞 a1/a2/a3 的索引位置。因此做二维采样时应始终写成 ni nj 1，
        # 再用 k_vect1/k_vect2 指向真实的面内方向；否则会退化成 1D 采样。
        kstart = [0.0, 0.0, 0.0]
        kstart[axis_i] = -0.5
        kstart[axis_j] = -0.5
        kv1 = [0.0, 0.0, 0.0]; kv1[axis_i] = 1.0
        kv2 = [0.0, 0.0, 0.0]; kv2[axis_j] = 1.0
        kv3 = [0.0, 0.0, 0.0]
        content = (
            "INPUT_PARAMETERS\n{\n"
            f"    nspin                          {nspin}\n"
            "    package                        ABACUS\n"
            f"    fermi_energy                   {fermi_ev:.12f}\n"
            "    fermi_energy_unit              eV\n"
            f"    HR_route                       {hr_route}\n"
            f"    SR_route                       {sr_route}\n"
            f"{rr_block}"
            "    HR_unit                        Ry\n"
            + ("    rR_unit                        Bohr\n" if rr_file is not None else "")
            + f"    max_kpoint_num                 {int(max_kpoint_num)}\n"
            "}\n\n"
            "LATTICE\n{\n"
            "    lattice_constant               1.0\n"
            "    lattice_constant_unit          Angstrom\n"
            "    lattice_vector\n"
            f"    {lattice_vectors[0,0]:.12f} {lattice_vectors[0,1]:.12f} {lattice_vectors[0,2]:.12f}\n"
            f"    {lattice_vectors[1,0]:.12f} {lattice_vectors[1,1]:.12f} {lattice_vectors[1,2]:.12f}\n"
            f"    {lattice_vectors[2,0]:.12f} {lattice_vectors[2,1]:.12f} {lattice_vectors[2,2]:.12f}\n"
            "}\n\n"
            "BAND_STRUCTURE\n{\n"
            "    wf_collect                     0\n"
            "    kpoint_mode                    mp\n"
            f"    mp_grid                        {ni} {nj} 1\n"
            f"    k_start                        {kstart[0]:.1f} {kstart[1]:.1f} {kstart[2]:.1f}\n"
            f"    k_vect1                        {kv1[0]:.1f} {kv1[1]:.1f} {kv1[2]:.1f}\n"
            f"    k_vect2                        {kv2[0]:.1f} {kv2[1]:.1f} {kv2[2]:.1f}\n"
            f"    k_vect3                        {kv3[0]:.1f} {kv3[1]:.1f} {kv3[2]:.1f}\n"
            "}\n"
        )
        dst.write_text(content, encoding="utf-8")

    def _read_kpoints_frac(self, kpt_path: Path) -> np.ndarray:
        arr = np.loadtxt(str(kpt_path))
        arr = np.atleast_2d(arr)
        if arr.shape[1] < 2:
            raise RuntimeError("kpt.dat 列数不足，无法解析 k 点坐标")
        if arr.shape[1] >= 3:
            return arr[:, :3]
        out = np.zeros((arr.shape[0], 3), dtype=float)
        out[:, :2] = arr[:, :2]
        return out

    def _real_to_2d_reciprocal(self, lattice_vectors: np.ndarray) -> np.ndarray:
        a1 = np.array(lattice_vectors[0][:2], dtype=float)
        a2 = np.array(lattice_vectors[1][:2], dtype=float)
        cross = a1[0] * a2[1] - a1[1] * a2[0]
        if np.isclose(cross, 0.0):
            raise ValueError("晶格矢量共线，无法计算二维倒格矢")
        b1 = 2 * np.pi * np.array([a2[1], -a2[0]]) / cross
        b2 = 2 * np.pi * np.array([-a1[1], a1[0]]) / cross
        return np.vstack([b1, b2])

    def _get_brillouin_zone(self, reciprocal_2d: np.ndarray) -> Optional[np.ndarray]:
        if Voronoi is None:
            return None
        points = []
        for i in range(-1, 2):
            for j in range(-1, 2):
                points.append(i * reciprocal_2d[0] + j * reciprocal_2d[1])
        points = np.array(points)
        vor = Voronoi(points)
        region_id = vor.point_region[4]
        region = vor.regions[region_id]
        if -1 in region or not region:
            return None
        polygon = np.array([vor.vertices[i] for i in region], dtype=float)
        centroid = polygon.mean(axis=0)
        angles = np.arctan2(polygon[:, 1] - centroid[1], polygon[:, 0] - centroid[0])
        polygon = polygon[np.argsort(angles)]
        polygon = np.vstack([polygon, polygon[0]])
        return polygon

    def _auto_choose_band(self, band_up: np.ndarray, band_dn: np.ndarray, fermi_ev: float) -> int:
        ref = np.minimum(np.abs(band_up - fermi_ev), np.abs(band_dn - fermi_ev))
        band_scores = np.nanmin(ref, axis=0)
        return int(np.nanargmin(band_scores))

    def _summarize_spin_splitting(
        self,
        split: np.ndarray,
        kxy: np.ndarray,
        selected_band: int,
        split_threshold_ev: float,
    ) -> Dict[str, Any]:
        abs_split = np.abs(split)
        i_max = int(np.nanargmax(abs_split))
        i_min = int(np.nanargmin(split))
        i_pos = int(np.nanargmax(split))
        return {
            "selected_band": int(selected_band),
            "max_abs_spin_splitting_ev": float(abs_split[i_max]),
            "max_abs_position_cart": [float(kxy[i_max, 0]), float(kxy[i_max, 1])],
            "max_positive_spin_splitting_ev": float(split[i_pos]),
            "max_positive_position_cart": [float(kxy[i_pos, 0]), float(kxy[i_pos, 1])],
            "min_spin_splitting_ev": float(split[i_min]),
            "min_position_cart": [float(kxy[i_min, 0]), float(kxy[i_min, 1])],
            "mean_abs_spin_splitting_ev": float(np.nanmean(abs_split)),
            "significant_spin_splitting": bool(float(abs_split[i_max]) >= float(split_threshold_ev)),
            "split_threshold_ev": float(split_threshold_ev),
        }

    def _plot_spin_splitting(
        self,
        out_png: Path,
        out_csv: Path,
        split: np.ndarray,
        k_frac: np.ndarray,
        lattice_vectors: np.ndarray,
        selected_band: int,
        fermi_ev: float,
        plot_mode: str,
        axis_i: int,
        axis_j: int,
    ) -> Dict[str, Any]:
        kxy, reciprocal2d = self._project_kpoints_to_plane(k_frac, lattice_vectors, axis_i, axis_j)
        kx = kxy[:, 0]
        ky = kxy[:, 1]
        # 如果当前投影退化成 1D，再按 kpt.dat 实际变化最大的两个分量重选一次平面
        if np.ptp(kx) < 1e-10 or np.ptp(ky) < 1e-10:
            alt_i, alt_j = self._choose_plot_axes_from_kfrac(k_frac)
            if (alt_i, alt_j) != (axis_i, axis_j):
                kxy, reciprocal2d = self._project_kpoints_to_plane(k_frac, lattice_vectors, alt_i, alt_j)
                kx = kxy[:, 0]
                ky = kxy[:, 1]
                axis_i, axis_j = alt_i, alt_j

        np.savetxt(
            out_csv,
            np.column_stack([k_frac[:, 0], k_frac[:, 1], k_frac[:, 2], kx, ky, split]),
            delimiter=",",
            header="k1_frac,k2_frac,k3_frac,kx_cart,ky_cart,spin_splitting_ev",
            comments="",
        )

        x_min, x_max = np.min(kx), np.max(kx)
        y_min, y_max = np.min(ky), np.max(ky)
        x_range = max(x_max - x_min, 1e-6)
        y_range = max(y_max - y_min, 1e-6)
        x_min -= 0.1 * x_range
        x_max += 0.1 * x_range
        y_min -= 0.1 * y_range
        y_max += 0.1 * y_range

        fig = plt.figure(figsize=(10, 8), dpi=150)
        ax = fig.add_subplot(111)
        render_mode = "scatter_fallback"
        if griddata is not None and np.ptp(kx) > 1e-10 and np.ptp(ky) > 1e-10:
            for grid_size, method in [(300, "cubic"), (220, "linear")]:
                try:
                    XI, YI = np.meshgrid(
                        np.linspace(x_min, x_max, grid_size),
                        np.linspace(y_min, y_max, grid_size),
                    )
                    ZI = griddata(np.column_stack([kx, ky]), split, (XI, YI), method=method)
                    im = ax.imshow(ZI, extent=[x_min, x_max, y_min, y_max], origin="lower", cmap="bwr", aspect="equal")
                    render_mode = f"griddata_{method}_{grid_size}"
                    break
                except MemoryError:
                    continue
                except Exception:
                    continue
            else:
                triang = mtri.Triangulation(kx, ky)
                im = ax.tricontourf(triang, split, levels=120, cmap="bwr")
                render_mode = "tricontourf_fallback"
        else:
            im = ax.scatter(kx, ky, c=split, cmap="bwr", s=16)
            render_mode = "scatter_fallback"

        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label("Spin Splitting (eV)")
        ax.set_xlabel("kx (1/Å)")
        ax.set_ylabel("ky (1/Å)")
        ax.set_title(f"Spin Splitting for Band {selected_band}")

        bz = self._get_brillouin_zone(reciprocal2d)
        if bz is not None:
            ax.plot(bz[:, 0], bz[:, 1], "k-", linewidth=2.0)

        ax.set_aspect("equal")
        fig.tight_layout()
        fig.savefig(out_png, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return {"n_kpoints": int(len(kx)), "render_mode": render_mode, "axis_pair": [int(axis_i), int(axis_j)]}

    def _write_candidate_report(
        self,
        out_json: Path,
        magnetic_summary: Dict[str, Any],
        split_summary: Dict[str, Any],
    ):
        compensated = bool(magnetic_summary.get("is_compensated_magnetism"))
        significant_split = bool(split_summary.get("significant_spin_splitting"))
        report = {
            "is_compensated_magnetism": compensated,
            "has_significant_spin_splitting": significant_split,
            "altermagnet_candidate": bool(compensated and significant_split),
            "notes": [
                "本报告仅为交错磁候选筛查结果，不构成严格对称性证明。",
                "建议结合磁空间群、SOC/非SOC 对照、不同磁构型能量比较进一步确认。",
            ],
            "magnetic_summary": magnetic_summary,
            "spin_splitting_summary": split_summary,
        }
        out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------------- tool entry ----------------
    def call(self, kwargs):
        cwd = Path(os.getcwd())
        args = kwargs.get("args") or {}

        note = str(args.get("note", "magnetism"))
        abacus_inputs_dir = args.get("abacus_inputs_dir")
        abacus_outputs_dir = args.get("abacus_outputs_dir")
        abacus_outputs_dir = args.get("abacus_outputs_dir")
        n_cpu = int(args.get("n_cpu", self.CPU))
        n_gpu = int(args.get("n_gpu", self.GPU))
        mpi_mode = int(args.get("mpi_mode", 1))
        pyatb_n_cpu = int(args.get("pyatb_n_cpu", n_cpu))
        allow_oversubscribe = bool(int(args.get("allow_oversubscribe", 0)))
        auto_downscale = bool(int(args.get("auto_downscale", 1)))
        overwrite_workdir = bool(int(args.get("overwrite_workdir", 1)))
        reuse_existing_scf = bool(int(args.get("reuse_existing_scf", 1)))

        site_magmoms = self._parse_site_magmoms(args.get("site_magmoms"))
        nspin_user = args.get("nspin")
        soc_user = args.get("soc")
        force_collinear = bool(int(args.get("force_collinear", 1)))

        kmesh_2d = str(args.get("kmesh_2d", "51 51 1"))
        band_index_user = args.get("band_index")
        auto_select_band = bool(int(args.get("auto_select_band", 1)))
        band_offset = int(args.get("band_offset", 0))
        fermi_user = args.get("fermi_energy_ev")
        plot_mode = str(args.get("plot_mode", "tricontourf"))
        max_kpoint_num = int(args.get("max_kpoint_num", 8000))

        total_mag_tol = float(args.get("total_mag_tol", 1e-3))
        min_abs_mag = float(args.get("min_abs_mag", 0.1))
        split_threshold_ev = float(args.get("split_threshold_ev", 1e-3))

        slots = self._detect_slots()
        if auto_downscale and n_cpu > slots:
            print(f"[auto_downscale] n_cpu 从 {n_cpu} 降到可用 slots={slots}")
            n_cpu = slots
        if auto_downscale and pyatb_n_cpu > slots:
            print(f"[auto_downscale] pyatb_n_cpu 从 {pyatb_n_cpu} 降到可用 slots={slots}")
            pyatb_n_cpu = slots

        resolved_src: Optional[Path] = None
        existing_outputs_mode = False
        if abacus_outputs_dir:
            p = Path(str(abacus_outputs_dir)).expanduser()
            if not p.is_absolute():
                p = (cwd / p).resolve()
            else:
                p = p.resolve()
            resolved_src = self._resolve_existing_outputs_dir(p)
            existing_outputs_mode = True
        elif abacus_inputs_dir:
            p = Path(str(abacus_inputs_dir)).expanduser()
            if not p.is_absolute():
                p = (cwd / p).resolve()
            else:
                p = p.resolve()
            if not p.exists() or not p.is_dir():
                raise FileNotFoundError(f"abacus_inputs_dir 不存在或不可用: {p}")
            resolved_src = p
        else:
            resolved_src = self._discover_ready_inputs_dir(cwd)
            if resolved_src is None:
                kwargs["tool_data"] = {"status": "need_abacus_prepare"}
                print("当前目录未发现可用的 abacus_inputs_dir，请先运行上游 prepare 工具。")
                return

        if not (resolved_src / "INPUT").exists():
            raise FileNotFoundError(f"输入目录缺少 INPUT: {resolved_src}")
        if not (resolved_src / "STRU").exists():
            raise FileNotFoundError(f"输入目录缺少 STRU: {resolved_src}")

        work_root = cwd / f"abacus_magnetism_{note}"
        if overwrite_workdir and work_root.exists():
            shutil.rmtree(work_root)
        work_root.mkdir(parents=True, exist_ok=True)

        if existing_outputs_mode and bool(int(args.get("reuse_existing_scf", 1))):
            work_abacus = resolved_src
        else:
            work_abacus = work_root / "abacus"
            self._copy_inputs_dir(resolved_src, work_abacus)

        inp = work_abacus / "INPUT"
        stru = work_abacus / "STRU"

        # 保证磁性和导出矩阵相关开关
        if nspin_user is not None:
            self._set_input_value(inp, "nspin", int(nspin_user))
        else:
            txt = inp.read_text(encoding="utf-8", errors="ignore")
            if re.search(r"^\s*nspin\s+1\b", txt, flags=re.I | re.M):
                self._set_input_value(inp, "nspin", 2)
        if soc_user is not None:
            self._set_input_value(inp, "lspinorb", int(soc_user))
        if force_collinear:
            self._set_input_value(inp, "noncolin", 0)
        self._ensure_flag_1(inp, "out_mat_hs2")

        if site_magmoms:
            self._apply_site_magmoms_to_stru(stru, site_magmoms)

        setting_abacus_calc_env(n_cpu=n_cpu, n_gpu=n_gpu, mpi_mode=mpi_mode)

        print("\n### Step 1/4: Running ABACUS SCF ...")
        if n_gpu >= 1:
            rc, out, err = self._run("bash -lc 'export OMP_NUM_THREADS=1; abacus'", cwd=work_abacus)
        elif mpi_mode == 0 or n_cpu <= 1:
            rc, out, err = self._run("bash -lc 'export OMP_NUM_THREADS=1; abacus'", cwd=work_abacus)
        else:
            rc, out, err = self._run(
                f"bash -lc 'export OMP_NUM_THREADS=1; {self._mpirun_cmd(n_cpu, allow_oversubscribe, slots)} abacus'",
                cwd=work_abacus,
            )
        (work_root / "abacus_stdout.log").write_text(out, encoding="utf-8")
        (work_root / "abacus_stderr.log").write_text(err, encoding="utf-8")
        if rc != 0:
            raise RuntimeError(f"ABACUS 运行失败（code={rc}）。请查看 abacus_stderr.log")

        out_dir = self._find_out_dir(work_abacus)
        run_logs = sorted(out_dir.glob("running*.log"), key=lambda p: p.stat().st_mtime)
        if not run_logs:
            run_logs = sorted([Path(p) for p in glob.glob(str(out_dir / "running*.log"))])
        running_log = run_logs[-1] if run_logs else None

        occ_auto, fermi_auto = (None, None)
        if running_log is not None:
            occ_auto, fermi_auto = self._parse_occ_and_fermi(running_log)

        print("\n### Step 2/4: Parsing magnetic summary ...")
        abacus_json_info = self._parse_abacus_json(
            [
                work_abacus / "abacus.json",
                out_dir / "abacus.json",
                resolved_src / "abacus.json",
            ]
        )
        metrics_info = self._parse_metrics_json([
            work_abacus / "metrics.json",
            out_dir / "metrics.json",
            resolved_src / "metrics.json",
        ])
        mulliken_path = out_dir / "mulliken.txt"
        if not mulliken_path.exists():
            for cand in [work_abacus / "mulliken.txt", resolved_src / "mulliken.txt"]:
                if cand.exists():
                    mulliken_path = cand
                    break
        mulliken_rows = self._parse_mulliken_atom_mags(mulliken_path)
        magnetic_summary = self._build_magnetic_summary(abacus_json_info, mulliken_rows, total_mag_tol, min_abs_mag)
        if metrics_info:
            magnetic_summary["metrics_json"] = metrics_info
        magnetic_summary_json = work_root / "magnetic_summary.json"
        magnetic_summary_json.write_text(json.dumps(magnetic_summary, ensure_ascii=False, indent=2), encoding="utf-8")

        hr_files, sr_files, rr_file = self._find_matrix_files(out_dir, work_abacus, resolved_src)
        if not hr_files or not sr_files:
            raise FileNotFoundError("未找到 HR/SR 矩阵文件，无法进行 pyatb 能带劈裂分析")

        fermi_ev = float(fermi_user) if fermi_user is not None else None
        if fermi_ev is None:
            fermi_json = magnetic_summary.get("fermi_energy_ev")
            if fermi_json is not None:
                fermi_ev = float(fermi_json)
        if fermi_ev is None and fermi_auto is not None:
            fermi_ev = float(fermi_auto)
        if fermi_ev is None:
            fermi_ev = 0.0
            print("[warning] 未能解析费米能，暂用 0.0 eV。")

        print("\n### Step 3/4: Running pyatb band sampling ...")
        work_pyatb = work_root / "pyatb_Band_Structure"
        work_pyatb.mkdir(parents=True, exist_ok=True)
        for f in hr_files + sr_files + ([rr_file] if rr_file is not None else []):
            if f is not None:
                shutil.copy2(f, work_pyatb / f.name)

        _, lv_bohr = self._read_lat0_and_vectors(stru)
        txt_inp = inp.read_text(encoding="utf-8", errors="ignore")
        m_spin = re.search(r"^\s*nspin\s+(\d+)", txt_inp, flags=re.I | re.M)
        nspin = int(m_spin.group(1)) if m_spin else 2

        # pyatb 示例使用 Angstrom 晶格；ABACUS STRU 的 lattice vectors 通常需要乘以 lat0(Bohr) 再转 Å。
        lat0_bohr, lv_unitless = self._read_lat0_and_vectors(stru)
        bohr_to_ang = 0.529177210903
        lattice_vectors_ang = lv_unitless * lat0_bohr * bohr_to_ang
        axis_i, axis_j, axis_vac = self._choose_inplane_axes(lattice_vectors_ang)

        self._write_pyatb_input(
            dst=work_pyatb / "Input",
            nspin=nspin,
            fermi_ev=float(fermi_ev),
            hr_files=hr_files,
            sr_files=sr_files,
            rr_file=rr_file,
            lattice_vectors=lattice_vectors_ang,
            kmesh_2d=kmesh_2d,
            max_kpoint_num=max_kpoint_num,
            axis_i=axis_i,
            axis_j=axis_j,
        )

        if mpi_mode == 0 or pyatb_n_cpu <= 1:
            rc2, out2, err2 = self._run("bash -lc 'export OMP_NUM_THREADS=1; pyatb'", cwd=work_pyatb)
        else:
            rc2, out2, err2 = self._run(
                f"bash -lc 'export OMP_NUM_THREADS=1; {self._mpirun_cmd(pyatb_n_cpu, allow_oversubscribe, slots)} pyatb'",
                cwd=work_pyatb,
            )
            if rc2 != 0 and pyatb_n_cpu > 1:
                rc2, out2b, err2b = self._run("bash -lc 'export OMP_NUM_THREADS=1; pyatb'", cwd=work_pyatb)
                out2 = out2 + "\n\n[serial fallback]\n" + out2b
                err2 = err2 + "\n\n[serial fallback]\n" + err2b
        (work_root / "pyatb_stdout.log").write_text(out2, encoding="utf-8")
        (work_root / "pyatb_stderr.log").write_text(err2, encoding="utf-8")
        if rc2 != 0:
            raise RuntimeError(f"pyatb 运行失败（code={rc2}）。请查看 pyatb_stderr.log")

        band_dir = work_pyatb / "Out" / "Band_Structure"
        band_up_dat = band_dir / "band_up.dat"
        band_dn_dat = band_dir / "band_dn.dat"
        kpt_dat = band_dir / "kpt.dat"
        if not band_up_dat.exists() or not band_dn_dat.exists() or not kpt_dat.exists():
            raise FileNotFoundError("未找到 band_up.dat / band_dn.dat / kpt.dat，无法绘制 spin splitting 图")

        band_up = np.loadtxt(str(band_up_dat))
        band_dn = np.loadtxt(str(band_dn_dat))
        band_up = np.atleast_2d(band_up)
        band_dn = np.atleast_2d(band_dn)
        if band_up.shape != band_dn.shape:
            raise RuntimeError("band_up.dat 与 band_dn.dat 形状不一致")
        nbands = band_up.shape[1]

        if band_index_user is not None:
            selected_band = int(band_index_user)
        elif auto_select_band:
            selected_band = self._auto_choose_band(band_up, band_dn, float(fermi_ev)) + band_offset
        else:
            selected_band = int(occ_auto or 0)
        selected_band = max(0, min(int(selected_band), nbands - 1))

        split = band_up[:, selected_band] - band_dn[:, selected_band]
        k_frac = self._read_kpoints_frac(kpt_dat)

        print("\n### Step 4/4: Post-processing spin splitting ...")
        spin_png = work_root / f"spin_splitting_band_{selected_band}.png"
        spin_csv = work_root / f"spin_splitting_band_{selected_band}.csv"
        plot_meta = self._plot_spin_splitting(
            out_png=spin_png,
            out_csv=spin_csv,
            split=split,
            k_frac=k_frac,
            lattice_vectors=lattice_vectors_ang,
            selected_band=selected_band,
            fermi_ev=float(fermi_ev),
            plot_mode=plot_mode,
            axis_i=axis_i,
            axis_j=axis_j,
        )

        kxy, reciprocal = self._project_kpoints_to_plane(k_frac, lattice_vectors_ang, axis_i, axis_j)
        split_summary = self._summarize_spin_splitting(split, kxy, selected_band, split_threshold_ev)
        split_summary.update(plot_meta)
        split_summary_json = work_root / "spin_splitting_summary.json"
        split_summary_json.write_text(json.dumps(split_summary, ensure_ascii=False, indent=2), encoding="utf-8")

        candidate_report_json = work_root / "altermagnet_candidate_report.json"
        self._write_candidate_report(candidate_report_json, magnetic_summary, split_summary)

        rel_work_root = self._safe_rel(work_root, cwd)
        rel_resolved_src = self._safe_rel(resolved_src, cwd)

        print("\n### 磁性 / 交错磁候选分析完成\n")
        print(f"工作目录: {rel_work_root}")
        print("关键输出：")
        print(f"- 输入目录   : {rel_resolved_src}")
        print(f"- 磁性摘要   : {self._safe_rel(magnetic_summary_json, cwd)}")
        print(f"- 劈裂摘要   : {self._safe_rel(split_summary_json, cwd)}")
        print(f"- 候选报告   : {self._safe_rel(candidate_report_json, cwd)}")
        print(f"- 数据 CSV   : {self._safe_rel(spin_csv, cwd)}")
        print(f"- 图像 PNG   : {self._safe_rel(spin_png, cwd)}")
        metrics_json_path = None
        for cand in [work_abacus / "metrics.json", out_dir / "metrics.json", resolved_src / "metrics.json"]:
            if cand.exists():
                metrics_json_path = cand
                break
        final_stru_path = None
        for cand in [out_dir / "STRU.cif", out_dir / "STRU_NOW.cif", out_dir / "STRU_ION_D", work_abacus / "STRU"]:
            if cand.exists():
                final_stru_path = cand
                break
        if metrics_json_path is not None:
            print(f"- metrics.json: {self._safe_rel(metrics_json_path, cwd)}")
        if mulliken_path.exists():
            print(f"- mulliken   : {self._safe_rel(mulliken_path, cwd)}")
        if final_stru_path is not None:
            print(f"- final STRU : {self._safe_rel(final_stru_path, cwd)}")

        metrics_json_path = None
        for cand in [work_abacus / "metrics.json", out_dir / "metrics.json", resolved_src / "metrics.json"]:
            if cand.exists():
                metrics_json_path = cand
                break
        final_stru_path = None
        for cand in [out_dir / "STRU.cif", out_dir / "STRU_NOW.cif", out_dir / "STRU_ION_D", work_abacus / "STRU"]:
            if cand.exists():
                final_stru_path = cand
                break

        kwargs["tool_data"] = {
            "status": "ok",
            "abacus_inputs_dir": rel_resolved_src,
            "work_dir": rel_work_root,
            "magnetic_summary_json": self._safe_rel(magnetic_summary_json, cwd),
            "spin_splitting_summary_json": self._safe_rel(split_summary_json, cwd),
            "spin_splitting_png": self._safe_rel(spin_png, cwd),
            "spin_splitting_csv": self._safe_rel(spin_csv, cwd),
            "selected_band": int(selected_band),
            "fermi_energy_ev": float(fermi_ev),
        }
        try:
            register_path(self, kwargs, "inputs_dir", rel_resolved_src)
        except Exception:
            pass
        try:
            register_path(self, kwargs, "work_dir", rel_work_root)
        except Exception:
            pass

    def inputShow(self, **kwargs):
        return (
            f"开始进行基于 ABACUS + pyatb 的 L2 磁性 / 交错磁候选分析，输入参数为 {kwargs.get('args', {})}。"
            "该工具要求上游已经准备好 ABACUS 输入目录；如仅有 POSCAR，请优先调用 L1 包装工具。"
        )


    def outputShow(self, kwargs):
        files: List[str] = []
        td = kwargs.get("tool_data", {}) or {}
        work_dir = td.get("work_dir")
        if work_dir and os.path.isdir(work_dir):
            selected = td.get("selected_band", 10)
            cand_files = [
                "magnetic_summary.json",
                "spin_splitting_summary.json",
                "altermagnet_candidate_report.json",
                f"spin_splitting_band_{selected}.csv",
                f"spin_splitting_band_{selected}.png",
                "abacus_stdout.log",
                "abacus_stderr.log",
                "pyatb_stdout.log",
                "pyatb_stderr.log",
                "abacus/abacus.json",
                "abacus/metrics.json",
                "abacus/OUT.ABACUS/mulliken.txt",
                "abacus/OUT.CST/mulliken.txt",
                "abacus/OUT.ABACUS/STRU.cif",
                "abacus/OUT.CST/STRU.cif",
                "abacus/OUT.ABACUS/STRU_NOW.cif",
                "abacus/OUT.CST/STRU_NOW.cif",
                "abacus/OUT.ABACUS/STRU_ION_D",
                "abacus/OUT.CST/STRU_ION_D",
                "pyatb_Band_Structure/Input",
            ]
            for rel in cand_files:
                p = os.path.join(work_dir, rel)
                if os.path.exists(p):
                    files.append(p)
        return f"{kwargs.get('stdout', '')}", files

    def summary(self, kwargs):
        report = "stdout: " + kwargs.get("stdout", "") + "\n" + "stderr: " + kwargs.get("stderr", "") + "\n"
        return (
            "ABACUS 磁性 / 交错磁候选分析 L2 内核执行情况：" + report +
            "请总结任务是否成功，提炼总磁矩、绝对磁矩、主要磁性原子、选中的 band、自旋劈裂图及候选交错磁结论。"
        )

    def resAlloc(self, kwargs):
        args = kwargs.get("args") or {}
        n_cpu = int(args.get("n_cpu", self.CPU))
        n_gpu = int(args.get("n_gpu", self.GPU))
        mem_per_cpu = int(args.get("mem_per_cpu", self.MEM_PER_CPU))
        partition = args.get("partition", self.PARTITION)
        kwargs["tip"] = f"Hardware: {n_cpu} CPU，{n_gpu} GPU, {mem_per_cpu} MB MEM each CPU。"
        return {
            "CPU": n_cpu,
            "MEM_PER_CPU": mem_per_cpu,
            "GPU": n_gpu,
            "PARTITION": partition,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run ABACUS magnetism / altermagnet candidate L2 kernel in standalone mode.")
    parser.add_argument("--abacus_inputs_dir", default=os.environ.get("abacus_inputs_dir"))
    parser.add_argument("--note", default=os.environ.get("note", "magnetism"))
    parser.add_argument("--n_cpu", type=int, default=int(os.environ.get("n_cpu", 6)))
    parser.add_argument("--n_gpu", type=int, default=int(os.environ.get("n_gpu", 1)))
    parser.add_argument("--mpi_mode", type=int, default=int(os.environ.get("mpi_mode", 1)))
    parser.add_argument("--pyatb_n_cpu", type=int, default=int(os.environ.get("pyatb_n_cpu", 6)))
    parser.add_argument("--site_magmoms", default=os.environ.get("site_magmoms"))
    parser.add_argument("--nspin", type=int, default=None)
    parser.add_argument("--soc", type=int, default=None)
    parser.add_argument("--kmesh_2d", default=os.environ.get("kmesh_2d", "51 51 1"))
    parser.add_argument("--band_index", type=int, default=None)
    parser.add_argument("--auto_select_band", type=int, default=int(os.environ.get("auto_select_band", 1)))
    parser.add_argument("--band_offset", type=int, default=int(os.environ.get("band_offset", 0)))
    parser.add_argument("--fermi_energy_ev", type=float, default=None)
    parser.add_argument("--plot_mode", default=os.environ.get("plot_mode", "tricontourf"))
    ns = parser.parse_args()
    kwargs = {"args": {k: v for k, v in vars(ns).items() if v is not None}}
    tool = abacus_worker_magnetism_pyatb()
    tool.call(kwargs)
