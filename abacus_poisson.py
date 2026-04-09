
from __future__ import annotations

from adam_community.tool import Tool

import glob
import json
import os
import re
import shutil
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Literal

import numpy as np
import pandas as pd

# headless env
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from utils.env_setting import setting_abacus_calc_env
from utils.path_registry import register_path
from abacustest.lib_prepare.abacus import ReadInput


class abacus_worker_poisson_ab(Tool, calltype="python"):
    """
    【L2】面内单轴应变 + 横向松弛（锁真空轴）计算泊松比，并自动整理每个应变点的输入/输出与POSCAR。

    适配“含真空层结构会被Agent重排晶格轴”的情况：
    - 自动识别真空轴（优先从 INPUT 的 kspacing 推断，最大 kspacing 方向视为真空轴；否则取最长晶格轴）
    - 只对面内两轴做应变（真空轴不做应变）
    - 每个应变点 cell-relax 时锁住：应变轴 + 真空轴；放开另一根面内轴，使其产生泊松响应

    输出（位于 <note>_poisson_work/）：
      - strain.dat：应变点列表
      - aa.dat：对面内轴1应变时，面内轴2的长度序列（单位：Å）
      - bb.dat：对面内轴2应变时，面内轴1的长度序列（单位：Å）
      - check_<axis>.csv：每个点的 target/relaxed 轴长核对（用于排查是否“锁轴没生效/点没跑到cell-relax”）
      - axis_map.json：真空轴/面内轴/锁轴策略说明
      - poisson_plot_<pair>.png：拟合图
      - points/：整理后的每个应变点文件夹（INPUT_used/STRU_input/STRU_relaxed/POSCAR_input/POSCAR_relaxed/logs）

    Args:
        abacus_inputs_dir (str): [PATH_REQUIRED] 必需。ABACUS 输入目录（INPUT/STRU/KPT/赝势/轨道等）。
        note (str): 必需。任务名（用于输出目录命名）。
        strain_max (float, optional): 最大应变（默认 0.01，对应 ±1%）。建议先小应变冒烟再增大。
        num_points (int, optional): 点数（默认 7，必须奇数保证含 0 点）。
        is_2d (Literal[0,1], optional): 是否二维/含真空体系。默认 1。为 1 时会自动锁真空轴。
        relax_first (Literal[0,1], optional): 是否先做平衡 cell-relax。默认 1。
        vacuum_axis (Literal["auto","a","b","c"], optional): 真空轴。默认 auto（从 kspacing/晶格长度推断）。
        extract_mode (Literal["norm","diag"], optional): 轴长提取方式：
            - norm：取晶格向量范数（适用于一般晶格）
            - diag：取对角分量（仅适用于晶格几乎正交，贴近你 VASP 脚本习惯）
        n_cpu (int, optional): 默认 6
        n_gpu (Literal[0,1], optional): 默认 1
        mpi_mode (Literal[0,1], optional): 默认 1
    """
    DISPLAY_NAME = "ABACUS 泊松比（面内单轴应变）计算工具"
    CONDA_ENV = "abacus-env"
    NETWORK = False
    collection_name = "ABACUS"
    PARTITION = "gpu"
    CPU = 6
    GPU = 1
    MEM_PER_CPU = 4000
    SIF = "abacus:1.0.5"
    LEVEL = 2

    # ---------- helpers: file ops ----------
    def _copy_inputs_dir(self, src: Path, dst: Path):
        import shutil
        ignore = shutil.ignore_patterns("OUT.*", "*.log", "*.png", "*.pdf", "__pycache__")
        shutil.copytree(src, dst, dirs_exist_ok=True, ignore=ignore)

    def _safe_copy(self, src: Path, dst: Path):
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.exists():
            shutil.copy2(src, dst)

    # ---------- helpers: STRU parse ----------
    def _read_lat0_and_vectors(self, stru_path: Path) -> Tuple[float, np.ndarray, int]:
        lines = stru_path.read_text(encoding="utf-8", errors="ignore").splitlines(True)
        lat0 = None
        lv_idx = None
        for i, line in enumerate(lines):
            if line.strip().upper() == "LATTICE_CONSTANT":
                lat0 = float(lines[i + 1].split()[0])
            if line.strip().upper() == "LATTICE_VECTORS":
                lv_idx = i
        if lat0 is None:
            raise ValueError(f"STRU 缺少 LATTICE_CONSTANT：{stru_path}")
        if lv_idx is None or lv_idx + 3 >= len(lines):
            raise ValueError(f"STRU 缺少 LATTICE_VECTORS：{stru_path}")
        vecs = []
        for k in range(3):
            parts = lines[lv_idx + 1 + k].split()
            vecs.append([float(parts[0]), float(parts[1]), float(parts[2])])
        return lat0, np.array(vecs, dtype=float), lv_idx

    def _write_vectors_back(self, stru_path: Path, lv_idx: int, vecs: np.ndarray):
        lines = stru_path.read_text(encoding="utf-8", errors="ignore").splitlines(True)
        for k in range(3):
            lines[lv_idx + 1 + k] = f"{vecs[k,0]:.12f} {vecs[k,1]:.12f} {vecs[k,2]:.12f}\n"
        stru_path.write_text("".join(lines), encoding="utf-8")

    def _apply_uniaxial_strain_to_stru(self, stru_path: Path, axis: Literal["a","b","c"], strain: float):
        _lat0, vecs, lv_idx = self._read_lat0_and_vectors(stru_path)
        axis_map = {"a": 0, "b": 1, "c": 2}
        vecs[axis_map[axis], :] *= (1.0 + float(strain))
        self._write_vectors_back(stru_path, lv_idx, vecs)

    def _axis_lengths(self, stru_path: Path, mode: Literal["norm","diag"]="norm") -> Dict[str,float]:
        lat0, vecs, _ = self._read_lat0_and_vectors(stru_path)
        real = vecs * lat0
        if mode == "diag":
            # for near-orthogonal lattices: take diagonal component magnitude
            a = float(abs(real[0,0]))
            b = float(abs(real[1,1]))
            c = float(abs(real[2,2]))
        else:
            a = float(np.linalg.norm(real[0]))
            b = float(np.linalg.norm(real[1]))
            c = float(np.linalg.norm(real[2]))
        
        # [UNIT CORRECTION]
        # ABACUS often uses LATTICE_CONSTANT ~ 1.8897 (Bohr).
        # If lat0 is in range [1.8, 2.0], we assume it is Bohr scaling factor,
        # but the user wants output in Angstrom.
        # So we convert Bohr -> Angstrom by multiplying ~0.529.
        # (Or dividing by ~1.8897).
        if 1.8 < lat0 < 2.0:
            BOHR_TO_ANG = 0.52917721067
            a *= BOHR_TO_ANG
            b *= BOHR_TO_ANG
            c *= BOHR_TO_ANG

        return {"a": a, "b": b, "c": c}

    def _get_atomic_thickness(self, stru_path: Path, axis_name: str, vacuum_axis: str) -> float:
        """
        Calculate atomic thickness along the vacuum axis.
        Supports both Direct and Cartesian coordinates.
        Includes automatic Bohr-to-Angstrom conversion if needed.
        """
        lat0, vecs, _ = self._read_lat0_and_vectors(stru_path)
        
        # Unit correction scale
        scale = 1.0
        if 1.8 < lat0 < 2.0:
            BOHR_TO_ANG = 0.52917721067
            scale = BOHR_TO_ANG

        lines = stru_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        pos_start = -1
        coord_type = "Cartesian"
        
        for i, line in enumerate(lines):
            if line.strip().upper() == "ATOMIC_POSITIONS":
                pos_start = i
                break
        
        if pos_start == -1: 
            return 0.0
        
        if pos_start + 1 < len(lines):
            ctype_line = lines[pos_start + 1].strip()
            if ctype_line.lower().startswith("direct"): coord_type = "Direct"
            elif ctype_line.lower().startswith("cartesian"): coord_type = "Cartesian"
        
        coords = []
        current_idx = pos_start + 2
        while current_idx < len(lines):
            line = lines[current_idx].strip()
            if not line: 
                current_idx += 1
                continue
            parts = line.split()
            try:
                # Expecting: Element x y z move_x move_y move_z
                # or: Element x y z
                if len(parts) < 4: # Element + 3 coords
                    # Sometimes just numbers if no element label on line?
                    # ABACUS STRU usually has Element label above block or per line?
                    # Standard STRU:
                    # AtomType
                    # Mag
                    # Count
                    # x y z m m m
                    # But here we are parsing flattened lines? 
                    # Wait, _read_lat0_and_vectors uses robust parsing? No, it just finds lines.
                    # Let's assume standard format where lines inside ATOMIC_POSITIONS are:
                    # x y z m m m (if "Element" block header style)
                    # or Element x y z (if VASP style? No ABACUS is specific)
                    # Actually ABACUS STRU:
                    # ATOMIC_POSITIONS
                    # Cartesian
                    # Fe
                    # 1.0
                    # 2
                    # 0.0 0.0 0.0 1 1 1
                    # ...
                    pass
                
                # Simplified parsing logic: try to find 3 floats in the line
                floats = []
                for p in parts:
                    try:
                        floats.append(float(p))
                    except ValueError:
                        pass
                if len(floats) >= 3:
                    coords.append(floats[:3])
            except ValueError: pass
            current_idx += 1
            
        if not coords: return 0.0
        coords = np.array(coords)
        
        if coord_type == "Direct":
            # Convert Direct to Cartesian (Angstrom, assuming vecs are in Ang/Bohr*lat0)
            # vecs is [3x3]. Real lattice = vecs * lat0
            real_vecs = vecs * lat0
            real_coords = np.dot(coords, real_vecs)
        else:
            # Cartesian. ABACUS Cartesian is usually in units of lat0.
            real_coords = coords * lat0

        # Apply final unit conversion (Bohr -> Angstrom) if detected
        real_coords *= scale
        
        axis_map = {"a": 0, "b": 1, "c": 2}
        idx = axis_map.get(vacuum_axis, 2)
        vals = real_coords[:, idx]
        thickness = float(np.max(vals) - np.min(vals))
        return thickness

    # ---------- helpers: vacuum axis ----------
    def _parse_kspacing(self, input_path: Path) -> Optional[Tuple[float,float,float]]:
        txt = input_path.read_text(encoding="utf-8", errors="ignore")
        m = re.search(r"^\s*kspacing\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s*$", txt, re.MULTILINE)
        if not m:
            return None
        return float(m.group(1)), float(m.group(2)), float(m.group(3))

    def _auto_vacuum_axis(self, base_dir: Path, extract_mode: Literal["norm","diag"]) -> Literal["a","b","c"]:
        # 1) prefer kspacing heuristic: largest kspacing => vacuum axis
        ks = None
        try:
            ks = self._parse_kspacing(base_dir / "INPUT")
        except Exception:
            ks = None
        if ks:
            # map kspacing components to axes a,b,c in current coordinate
            kmap = {"a": ks[0], "b": ks[1], "c": ks[2]}
            return max(kmap, key=kmap.get)  # largest
        # 2) fallback: longest lattice axis
        lens = self._axis_lengths(base_dir / "STRU", mode=extract_mode)
        return max(lens, key=lens.get)

    # ---------- helpers: ensure INPUT shows what we actually run ----------
    def _force_cell_relax_input(self, input_path: Path, fixed_axes: Optional[str]):
        """
        Ensure INPUT contains:
          - calculation cell-relax
          - fixed_axes <...>   (if provided)
        This prevents "some points still show relax" confusion and ensures consistent behavior.
        """
        lines = input_path.read_text(encoding="utf-8", errors="ignore").splitlines(True)
        def set_kv(key: str, value: str):
            nonlocal lines
            pat = re.compile(rf"^\s*{re.escape(key)}\s+.*$", re.IGNORECASE)
            for i, ln in enumerate(lines):
                if pat.match(ln):
                    lines[i] = f"{key}\t{value}\n"
                    return
            # append near end
            lines.append(f"{key}\t{value}\n")

        set_kv("calculation", "cell-relax")
        if fixed_axes is None:
            # if fixed_axes exists, set to None for transparency
            set_kv("fixed_axes", "None")
        else:
            set_kv("fixed_axes", fixed_axes)

        input_path.write_text("".join(lines), encoding="utf-8")

    # ---------- helpers: run relax with signature-adaptation ----------
    def _cell_relax(
        self,
        inputs_dir: Path,
        force_thr_ev: Optional[float],
        stress_thr_kbar: Optional[float],
        max_steps: int,
        fixed_axes: Optional[str],
    ) -> dict:
        """
        Call abacus_do_relax with best-effort signature compatibility.
        Always requests lattice relaxation (cell-relax) with fixed_axes constraints.
        """
        try:
            from abacusagent.modules.submodules.relax import abacus_do_relax
        except ImportError as e:
            raise ImportError("Cannot import abacus_do_relax from abacus-agent-tools") from e

        import inspect
        sig = inspect.signature(abacus_do_relax)
        params = sig.parameters

        # build common kwargs, but only pass those supported
        common = {
            "force_thr_ev": force_thr_ev,
            "stress_thr_kbar": stress_thr_kbar,
            "max_steps": max_steps,
            "relax_cell": True,
            "fixed_axes": fixed_axes,
            "relax_method": None,
            "relax_new": True,
        }
        kwargs = {k: v for k, v in common.items() if k in params}

        # inputs dir arg name variants
        dir_keys = ["abacus_inputs_dir", "inputs_dir", "input_dir", "workdir", "work_dir"]
        dir_key = next((k for k in dir_keys if k in params), None)
        if dir_key is not None:
            kwargs[dir_key] = inputs_dir
            res = abacus_do_relax(**kwargs)
        else:
            # fallback positional
            res = abacus_do_relax(inputs_dir, **kwargs)

        if isinstance(res, dict) and res.get("message"):
            raise RuntimeError(f"cell-relax failed: {res['message']}")
        if not isinstance(res, dict):
            raise RuntimeError("cell-relax returned unexpected result type")
        return res

    # ---------- helpers: POSCAR conversion ----------
    def _write_poscar(self, stru_like: Path, out_poscar: Path):
        """
        Convert STRU/STRU_NOW.cif to POSCAR using ASE if available.
        Falls back to copying cif if conversion fails.
        """
        out_poscar.parent.mkdir(parents=True, exist_ok=True)
        try:
            from ase.io import read, write
            atoms = read(str(stru_like))
            write(str(out_poscar), atoms, format="vasp")
        except Exception:
            # fallback: keep original
            shutil.copy2(stru_like, out_poscar.with_suffix(stru_like.suffix))

    # ---------- plotting ----------
    def _plot_like_script(
        self, 
        strains: np.ndarray, 
        data_a: np.ndarray, 
        data_b: np.ndarray, 
        out_png: Path,
        mode: Literal["inplane", "outplane"] = "inplane"
    ):
        """
        Plot Poisson ratio fitting.
        mode="inplane": labels "In-plane a/b direction", y-axis "Transverse Strain"
        mode="outplane": labels "Out-of-plane a/b direction", y-axis "Out-of-plane Strain"
        """
        idx0 = len(strains) // 2
        # Avoid division by zero if center point is 0 (unlikely for length/thickness but safe check)
        # Actually data_a[idx0] is the relaxed length/thickness at 0 strain.
        val0_a = data_a[idx0]
        val0_b = data_b[idx0]
        
        a_proc = data_a / val0_a - 1.0
        b_proc = data_b / val0_b - 1.0

        # Calculate fit on RAW data to get standard Poisson ratio coefficients
        coeffs_a = np.polyfit(strains, a_proc, 2)
        coeffs_b = np.polyfit(strains, b_proc, 2)

        b_a = float(coeffs_a[1])
        b_b = float(coeffs_b[1])

        # Plotting: Convert to Percentage (%)
        strains_pct = strains * 100.0
        a_proc_pct = a_proc * 100.0
        b_proc_pct = b_proc * 100.0

        # Fit on % data for the plot lines
        coeffs_a_pct = np.polyfit(strains_pct, a_proc_pct, 2)
        coeffs_b_pct = np.polyfit(strains_pct, b_proc_pct, 2)

        x_fit = np.linspace(strains_pct.min(), strains_pct.max(), 200)
        y_fit_a = np.polyval(coeffs_a_pct, x_fit)
        y_fit_b = np.polyval(coeffs_b_pct, x_fit)

        fig, ax = plt.subplots()
        
        if mode == "inplane":
            label_a = "In-plane a-direction"
            label_b = "In-plane b-direction"
            ylabel = "Transverse Strain (%)"
        else:
            label_a = "Out-of-plane a-direction"
            label_b = "Out-of-plane b-direction"
            ylabel = "Out-of-plane Strain (%)"

        ax.plot(x_fit, y_fit_a, color="C0", label=label_a)
        ax.scatter(strains_pct, a_proc_pct, color="C0", marker="o")
        ax.plot(x_fit, y_fit_b, color="C1", label=label_b)
        ax.scatter(strains_pct, b_proc_pct, color="C1", marker="o")
        
        ax.set_xlabel("Strain (%)", fontsize=14)
        ax.set_ylabel(ylabel, fontsize=14)
        ax.set_title("Poisson's Ratio Fitting", fontsize=16)
        
        ax.spines["top"].set_visible(True)
        ax.spines["right"].set_visible(True)
        ax.tick_params(top=True, right=True, direction="in", labelsize=12)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="upper right", fontsize=12)

        # Calculate nu from raw coefficients (b_a, b_b are slope of linear term)
        # Poisson ratio nu = -d(trans)/d(axial) ~ -slope
        nu_a = -b_a
        nu_b = -b_b

        # Display equation and nu
        # Using % coefficients for the equation to match the plot units
        # Note: Linear coeff of % plot should be approx same as raw if linear relationship holds
        prefix_a = "In-plane a" if mode == "inplane" else "Out-of-plane a"
        prefix_b = "In-plane b" if mode == "inplane" else "Out-of-plane b"

        text_a = (f"{prefix_a}: $y = {coeffs_a_pct[0]:.4f}x^2 {coeffs_a_pct[1]:+.4f}x {coeffs_a_pct[2]:+.4f}$\n"
                  f"$\\nu = {nu_a:.4f}$")
        text_b = (f"{prefix_b}: $y = {coeffs_b_pct[0]:.4f}x^2 {coeffs_b_pct[1]:+.4f}x {coeffs_b_pct[2]:+.4f}$\n"
                  f"$\\nu = {nu_b:.4f}$")

        # Position text at bottom left
        ax.text(0.05, 0.15, text_a, transform=ax.transAxes, color="C0", fontsize=11)
        ax.text(0.05, 0.05, text_b, transform=ax.transAxes, color="C1", fontsize=11)

        fig.savefig(out_png, dpi=300, bbox_inches="tight")
        plt.close(fig)

        return coeffs_a, coeffs_b, -b_a, -b_b

    # ---------- tool entry ----------
    def call(self, kwargs):
        cwd = os.getcwd()
        args = kwargs["args"]

        abacus_inputs_dir = args.get("abacus_inputs_dir")
        note = args.get("note", "poisson")

        strain_max = float(args.get("strain_max", 0.05))
        num_points = int(args.get("num_points", 11))

        is_2d_flag = int(args.get("is_2d", 1))
        relax_first_flag = int(args.get("relax_first", 1))
        vacuum_axis_arg = args.get("vacuum_axis", "auto")
        extract_mode = args.get("extract_mode", "diag")

        n_cpu = int(args.get("n_cpu", self.CPU))
        n_gpu = int(args.get("n_gpu", self.GPU))
        mpi_mode = int(args.get("mpi_mode", 1))

        setting_abacus_calc_env(n_cpu=n_cpu, n_gpu=n_gpu, mpi_mode=mpi_mode)

        if not abacus_inputs_dir:
            raise FileNotFoundError("必须提供有效的 abacus_inputs_dir")
        base_dir = Path(abacus_inputs_dir).absolute()
        if not base_dir.exists() or not base_dir.is_dir():
            raise FileNotFoundError(f"ABACUS 输入目录不存在：{base_dir}")

        if num_points % 2 == 0 or num_points < 3:
            raise ValueError("num_points 必须为 >=3 的奇数（例如 3/5/7/11），确保包含 0 应变点。")
        if strain_max <= 0:
            raise ValueError("strain_max 必须为正数，例如 0.01。")

        is_2d = (is_2d_flag == 1)
        relax_first = (relax_first_flag == 1)

        # parse relax thresholds from base INPUT
        input_param = ReadInput(str(base_dir / "INPUT"))
        max_steps = int(input_param.get("relax_nmax", 100))
        force_thr_ev = input_param.get("force_thr_ev", None)
        force_thr_ev = float(force_thr_ev) if force_thr_ev is not None else None
        stress_thr_kbar = input_param.get("stress_thr", None)
        stress_thr_kbar = float(stress_thr_kbar) if stress_thr_kbar is not None else None

        strains = np.linspace(-strain_max, strain_max, num_points)

        work_root = Path.cwd() / f"{note}_poisson_work"
        work_root.mkdir(parents=True, exist_ok=True)
        points_root = work_root / "points"
        points_root.mkdir(parents=True, exist_ok=True)

        # equilibrium (optional)
        if relax_first:
            eq_dir = work_root / "equilibrium_inputs"
            if not eq_dir.exists():
                self._copy_inputs_dir(base_dir, eq_dir)
            # decide vacuum axis for eq stage too
            if vacuum_axis_arg in ("a","b","c"):
                vacuum_axis = vacuum_axis_arg
            else:
                vacuum_axis = self._auto_vacuum_axis(eq_dir, extract_mode=extract_mode)
            eq_fixed_axes = vacuum_axis if is_2d else None

            # ensure INPUT shows cell-relax + fixed_axes (for transparency)
            self._force_cell_relax_input(eq_dir / "INPUT", eq_fixed_axes)

            eq_res = self._cell_relax(
                inputs_dir=eq_dir,
                force_thr_ev=force_thr_ev,
                stress_thr_kbar=stress_thr_kbar,
                max_steps=max_steps,
                fixed_axes=eq_fixed_axes,
            )
            eq_new_dir = Path(eq_res.get("new_abacus_inputs_dir", eq_dir))
        else:
            eq_new_dir = base_dir
            if vacuum_axis_arg in ("a","b","c"):
                vacuum_axis = vacuum_axis_arg
            else:
                vacuum_axis = self._auto_vacuum_axis(eq_new_dir, extract_mode=extract_mode)

        # in-plane axes are the other two
        axes_all = ["a","b","c"]
        inplane_axes = [x for x in axes_all if x != vacuum_axis]
        ax1, ax2 = inplane_axes[0], inplane_axes[1]
        pair_name = f"{ax1}{ax2}"

        axis_map = {
            "vacuum_axis_current": vacuum_axis,
            "inplane_axes_current": inplane_axes,
            "definition": {
                "aa.dat": f"strain {ax1} -> measure {ax2} (In-plane)",
                "bb.dat": f"strain {ax2} -> measure {ax1} (In-plane)",
                "ac.dat": f"strain {ax1} -> measure {vacuum_axis} (Out-of-plane Thickness)",
                "bc.dat": f"strain {ax2} -> measure {vacuum_axis} (Out-of-plane Thickness)",
                "fixed_axes_rule": "lock(strain_axis + vacuum_axis), relax other in-plane axis",
            },
        }
        (work_root / "axis_map.json").write_text(json.dumps(axis_map, indent=2, ensure_ascii=False), encoding="utf-8")

        # reference lengths
        ref_lens = self._axis_lengths(eq_new_dir / "STRU", mode=extract_mode)
        ref_thickness = self._get_atomic_thickness(eq_new_dir / "STRU", vacuum_axis, vacuum_axis)
        print(f"Reference thickness along {vacuum_axis}: {ref_thickness:.6f} Angstrom")

        # ----------------------------------------------------------------------
        # Loop 1: Strain ax1 (e.g. 'a')
        # ----------------------------------------------------------------------
        aa_vals: List[float] = [] # In-plane response (measure ax2)
        ac_vals: List[float] = [] # Out-of-plane response (measure thickness)
        check_rows_a: List[Dict[str, object]] = []

        for eps in strains:
            p_dir = work_root / f"strain_{ax1}_{eps:+.4f}"
            if not p_dir.exists():
                self._copy_inputs_dir(eq_new_dir, p_dir)

            # apply strain on ax1 in STRU
            self._apply_uniaxial_strain_to_stru(p_dir / "STRU", axis=ax1, strain=float(eps))

            # lock strain axis + vacuum axis for 2d; for 3d we still lock strain axis to keep imposed eps
            fixed = "".join(sorted(set([ax1, vacuum_axis])))
            if not is_2d:
                fixed = ax1  # 3D: lock only strain axis
            self._force_cell_relax_input(p_dir / "INPUT", fixed)

            res = self._cell_relax(
                inputs_dir=p_dir,
                force_thr_ev=force_thr_ev,
                stress_thr_kbar=stress_thr_kbar,
                max_steps=max_steps,
                fixed_axes=fixed,
            )
            new_dir = Path(res.get("new_abacus_inputs_dir", p_dir))
            
            # 1. Measure In-plane (ax2)
            lens_relaxed = self._axis_lengths(new_dir / "STRU", mode=extract_mode)
            aa_vals.append(float(lens_relaxed[ax2]))
            
            # 2. Measure Out-of-plane (Thickness)
            thickness = self._get_atomic_thickness(new_dir / "STRU", vacuum_axis, vacuum_axis)
            ac_vals.append(thickness)

            # check: did strain axis stay at target?
            axial_target = ref_lens[ax1] * (1.0 + float(eps))
            check_rows_a.append({
                "eps": float(eps),
                "strain_axis": ax1,
                "vacuum_axis": vacuum_axis,
                "fixed_axes": fixed,
                "axial_target_A": axial_target,
                "axial_relaxed_A": float(lens_relaxed[ax1]),
                "trans_relaxed_A": float(lens_relaxed[ax2]),
                "thickness_relaxed": thickness,
            })

            # organize point folder
            tag = f"{ax1}_{eps:+.4f}"
            out_dir = points_root / tag
            out_dir.mkdir(parents=True, exist_ok=True)

            self._safe_copy(p_dir / "INPUT", out_dir / "INPUT_used")
            self._safe_copy(p_dir / "STRU", out_dir / "STRU_input")
            self._safe_copy(new_dir / "STRU", out_dir / "STRU_relaxed")

            for cand in [p_dir / "abacus.log", new_dir / "abacus.log"]:
                if cand.exists():
                    self._safe_copy(cand, out_dir / "abacus.log")
                    break
            for cand in [p_dir / "warning.log", new_dir / "warning.log", p_dir / "OUT.ABACUS" / "warning.log", new_dir / "OUT.ABACUS" / "warning.log"]:
                if cand.exists():
                    self._safe_copy(cand, out_dir / "warning.log")
                    break
            for glob_pat in [
                str(p_dir / "OUT.ABACUS" / "running_*.log"),
                str(new_dir / "OUT.ABACUS" / "running_*.log"),
                str(p_dir / "running_*.log"),
                str(new_dir / "running_*.log"),
            ]:
                for fp in glob.glob(glob_pat):
                    self._safe_copy(Path(fp), out_dir / Path(fp).name)

            self._write_poscar(out_dir / "STRU_input", out_dir / "POSCAR_input")
            self._write_poscar(out_dir / "STRU_relaxed", out_dir / "POSCAR_relaxed")

        aa_vals = np.array(aa_vals, dtype=float)
        ac_vals = np.array(ac_vals, dtype=float)
        np.savetxt(work_root / "aa.dat", aa_vals, fmt="%.10f", header=f"{ax2}-length(Angstrom) under strain {ax1}")
        np.savetxt(work_root / "ac.dat", ac_vals, fmt="%.10f", header=f"Thickness(Angstrom) under strain {ax1}")
        pd.DataFrame(check_rows_a).to_csv(work_root / f"check_{ax1}.csv", index=False)

        # ----------------------------------------------------------------------
        # Loop 2: Strain ax2 (e.g. 'b')
        # ----------------------------------------------------------------------
        bb_vals: List[float] = [] # In-plane response (measure ax1)
        bc_vals: List[float] = [] # Out-of-plane response (measure thickness)
        check_rows_b: List[Dict[str, object]] = []

        for eps in strains:
            p_dir = work_root / f"strain_{ax2}_{eps:+.4f}"
            if not p_dir.exists():
                self._copy_inputs_dir(eq_new_dir, p_dir)

            self._apply_uniaxial_strain_to_stru(p_dir / "STRU", axis=ax2, strain=float(eps))

            fixed = "".join(sorted(set([ax2, vacuum_axis])))
            if not is_2d:
                fixed = ax2
            self._force_cell_relax_input(p_dir / "INPUT", fixed)

            res = self._cell_relax(
                inputs_dir=p_dir,
                force_thr_ev=force_thr_ev,
                stress_thr_kbar=stress_thr_kbar,
                max_steps=max_steps,
                fixed_axes=fixed,
            )
            new_dir = Path(res.get("new_abacus_inputs_dir", p_dir))
            
            # 1. Measure In-plane (ax1)
            lens_relaxed = self._axis_lengths(new_dir / "STRU", mode=extract_mode)
            bb_vals.append(float(lens_relaxed[ax1]))
            
            # 2. Measure Out-of-plane (Thickness)
            thickness = self._get_atomic_thickness(new_dir / "STRU", vacuum_axis, vacuum_axis)
            bc_vals.append(thickness)

            axial_target = ref_lens[ax2] * (1.0 + float(eps))
            check_rows_b.append({
                "eps": float(eps),
                "strain_axis": ax2,
                "vacuum_axis": vacuum_axis,
                "fixed_axes": fixed,
                "axial_target_A": axial_target,
                "axial_relaxed_A": float(lens_relaxed[ax2]),
                "trans_relaxed_A": float(lens_relaxed[ax1]),
                "thickness_relaxed": thickness,
            })

            tag = f"{ax2}_{eps:+.4f}"
            out_dir = points_root / tag
            out_dir.mkdir(parents=True, exist_ok=True)
            self._safe_copy(p_dir / "INPUT", out_dir / "INPUT_used")
            self._safe_copy(p_dir / "STRU", out_dir / "STRU_input")
            self._safe_copy(new_dir / "STRU", out_dir / "STRU_relaxed")

            for cand in [p_dir / "abacus.log", new_dir / "abacus.log"]:
                if cand.exists():
                    self._safe_copy(cand, out_dir / "abacus.log")
                    break
            for cand in [p_dir / "warning.log", new_dir / "warning.log", p_dir / "OUT.ABACUS" / "warning.log", new_dir / "OUT.ABACUS" / "warning.log"]:
                if cand.exists():
                    self._safe_copy(cand, out_dir / "warning.log")
                    break
            for glob_pat in [
                str(p_dir / "OUT.ABACUS" / "running_*.log"),
                str(new_dir / "OUT.ABACUS" / "running_*.log"),
                str(p_dir / "running_*.log"),
                str(new_dir / "running_*.log"),
            ]:
                for fp in glob.glob(glob_pat):
                    self._safe_copy(Path(fp), out_dir / Path(fp).name)

            self._write_poscar(out_dir / "STRU_input", out_dir / "POSCAR_input")
            self._write_poscar(out_dir / "STRU_relaxed", out_dir / "POSCAR_relaxed")

        bb_vals = np.array(bb_vals, dtype=float)
        bc_vals = np.array(bc_vals, dtype=float)
        np.savetxt(work_root / "bb.dat", bb_vals, fmt="%.10f", header=f"{ax1}-length(Angstrom) under strain {ax2}")
        np.savetxt(work_root / "bc.dat", bc_vals, fmt="%.10f", header=f"Thickness(Angstrom) under strain {ax2}")
        np.savetxt(work_root / "strain.dat", strains, fmt="%.8f")
        pd.DataFrame(check_rows_b).to_csv(work_root / f"check_{ax2}.csv", index=False)

        # ----------------------------------------------------------------------
        # Plotting & Reporting
        # ----------------------------------------------------------------------
        print("\n=== Fitting Results ===")
        
        # 1. In-plane
        plot_png_in = work_root / f"poisson_plot_{pair_name}_inplane.png"
        coeffs_aa, coeffs_bb, nu_in_1, nu_in_2 = self._plot_like_script(
            strains, aa_vals, bb_vals, plot_png_in, mode="inplane"
        )
        print(f"\n[In-plane] {ax1}->{ax2}: nu = {nu_in_1:.6f}")
        print(f"[In-plane] {ax2}->{ax1}: nu = {nu_in_2:.6f}")

        # 2. Out-of-plane
        plot_png_out = work_root / f"poisson_plot_{pair_name}_outplane.png"
        coeffs_ac, coeffs_bc, nu_out_1, nu_out_2 = self._plot_like_script(
            strains, ac_vals, bc_vals, plot_png_out, mode="outplane"
        )
        print(f"\n[Out-of-plane] {ax1}->thickness: nu = {nu_out_1:.6f}")
        print(f"[Out-of-plane] {ax2}->thickness: nu = {nu_out_2:.6f}")

        summary = {
            "vacuum_axis_current": vacuum_axis,
            "inplane_axes_current": inplane_axes,
            "pair": pair_name,
            "inplane": {
                "fit_coeffs_aa": [float(x) for x in coeffs_aa],
                "fit_coeffs_bb": [float(x) for x in coeffs_bb],
                "nu_aa": float(nu_in_1),
                "nu_bb": float(nu_in_2),
            },
            "outplane": {
                "fit_coeffs_ac": [float(x) for x in coeffs_ac],
                "fit_coeffs_bc": [float(x) for x in coeffs_bc],
                "nu_ac": float(nu_out_1),
                "nu_bc": float(nu_out_2),
            }
        }
        (work_root / "poisson_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

        # report
        rel_work_root = os.path.relpath(str(work_root), cwd)
        print("\n### 泊松比综合计算报告\n")
        print(f"工作目录: {rel_work_root}")
        print(f"真空轴: {vacuum_axis}, 面内轴: {ax1}, {ax2}")
        print(f"应变范围: ±{strain_max}, 点数: {num_points}")
        print("\n输出文件清单：")
        print(f"  - 面内数据: aa.dat, bb.dat, {plot_png_in.name}")
        print(f"  - 面外数据: ac.dat, bc.dat, {plot_png_out.name}")
        print(f"  - 汇总: poisson_summary.json, axis_map.json")
        print(f"  - 详情: points/ 文件夹")

        kwargs["tool_data"] = {
            "work_root": rel_work_root,
            "plot_png_in": os.path.relpath(str(plot_png_in), cwd),
            "plot_png_out": os.path.relpath(str(plot_png_out), cwd),
            "aa_dat": os.path.relpath(str(work_root / "aa.dat"), cwd),
            "bb_dat": os.path.relpath(str(work_root / "bb.dat"), cwd),
            "ac_dat": os.path.relpath(str(work_root / "ac.dat"), cwd),
            "bc_dat": os.path.relpath(str(work_root / "bc.dat"), cwd),
            "strain_dat": os.path.relpath(str(work_root / "strain.dat"), cwd),
            "poisson_summary": os.path.relpath(str(work_root / "poisson_summary.json"), cwd),
        }
        register_path(self, kwargs, "work_dir", rel_work_root)

    def inputShow(self, **kwargs):
        return f"开始进行泊松比计算（面内单轴应变 + 锁真空轴 cell-relax），输入参数：{kwargs['args']}"

    def outputShow(self, kwargs):
        files = []
        td = kwargs.get("tool_data", {})
        keys = [
            "plot_png_in", "plot_png_out", 
            "aa_dat", "bb_dat", "ac_dat", "bc_dat", 
            "strain_dat", "poisson_summary"
        ]
        for k in keys:
            p = td.get(k)
            if p and os.path.exists(p):
                files.append(p)
        return f"{kwargs['stdout']}", files

    def summary(self, kwargs):
        report = "stdout: " + kwargs.get("stdout","") + "\n" + "stderr: " + kwargs.get("stderr","") + "\n"
        return f"泊松比计算任务执行情况：{report}。请总结并提示用户查看 axis_map.json / check_*.csv / poisson_summary.json。"

    def resAlloc(self, kwargs):
        n_cpu = int(kwargs["args"].get("n_cpu", self.CPU))
        n_gpu = int(kwargs["args"].get("n_gpu", self.GPU))
        mem_per_cpu = int(kwargs["args"].get("mem_per_cpu", self.MEM_PER_CPU))
        partition = kwargs["args"].get("partition", self.PARTITION)
        kwargs["tip"] = f"Hardware: {n_cpu} CPU，{n_gpu} GPU, {mem_per_cpu} MB MEM each CPU。"
        return {"CPU": n_cpu, "MEM_PER_CPU": mem_per_cpu, "GPU": n_gpu, "PARTITION": partition}
