from __future__ import annotations

from adam_community.tool import Tool

import argparse
import glob
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# headless plotting
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from utils.env_setting import setting_abacus_calc_env
from utils.path_registry import register_path


class abacus_worker_absorption_pyatb(Tool, calltype="python"):
    """
    ABACUS + pyatb 光吸收 L2 计算内核。

    设计原则：
    1) 本工具只消费“已经准备好的” ABACUS 输入目录（INPUT/STRU/KPT/赝势/轨道等）。
    2) 若未显式提供 abacus_inputs_dir，会尝试在当前目录自动发现最近生成的 prepare 目录。
    3) 若当前目录只有 POSCAR 且尚未 prepare，不再抛出刺眼 traceback，而是温和返回 need_abacus_prepare。

    Args:
        abacus_inputs_dir (str, optional): 已准备好的 ABACUS 输入目录。
        note (str, optional): 任务备注，默认 absorption。
        n_cpu (int, optional): ABACUS CPU 核数，默认 6。
        n_gpu (int, optional): GPU 卡数，默认 1。单卡 GPU 时默认不走 mpirun。
        mpi_mode (0|1, optional): 是否启用 MPI，默认 1。
        pyatb_n_cpu (int, optional): pyatb 核数，默认同 n_cpu。
        allow_oversubscribe (0|1, optional): 是否允许 oversubscribe，默认 0。
        auto_downscale (0|1, optional): 是否按可用 slots 自动降配，默认 1。
        overwrite_workdir (0|1, optional): 是否覆盖已有工作目录，默认 1。

        omega_min (float, optional): 默认 0.0 eV。
        omega_max (float, optional): 默认 30.0 eV。
        domega (float, optional): 默认 0.01 eV。
        eta (float, optional): 默认 0.1 eV。
        grid (str, optional): k 网格字符串，默认 "20 20 20"。

        occ_band (int, optional): 手动指定占据带数。
        fermi_energy_ev (float, optional): 手动指定费米能（eV）。
        average_diagonal (0|1, optional): 是否做 (xx+yy+zz)/3 平均，默认 1。
        alpha_unit ("cm-1"|"m-1", optional): 吸收系数单位，默认 "cm-1"。
    """

    DISPLAY_NAME = "ABACUS_光吸收_pyatb_L2计算内核"
    CONDA_ENV = "abacus-env"
    NETWORK = False
    collection_name = "ABACUS"
    PARTITION = "gpu"
    CPU = 6
    GPU = 1
    MEM_PER_CPU = 4000
    SIF = "abacus:1.0.5"
    LEVEL = 2

    # ---------------- helpers ----------------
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

    def _ensure_flag_1(self, input_path: Path, key: str):
        lines = input_path.read_text(encoding="utf-8", errors="ignore").splitlines(True)
        pat = re.compile(rf"^\s*{re.escape(key)}\s+.*$", re.I)
        hit = False
        for i, ln in enumerate(lines):
            if pat.match(ln):
                lines[i] = f"{key:<18} 1\n"
                hit = True
                break
        if not hit:
            if lines and not lines[-1].endswith("\n"):
                lines[-1] += "\n"
            lines.append(f"{key:<18} 1\n")
        input_path.write_text("".join(lines), encoding="utf-8")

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

    def _is_layered_structure(self, lat0: float, lv: np.ndarray) -> bool:
        """Heuristic: treat as layered/2D if one lattice length is much larger than the other two."""
        vecs = np.array(lv, dtype=float) * float(lat0)
        lens = np.linalg.norm(vecs, axis=1)
        if len(lens) != 3:
            return False
        s = np.sort(lens)
        # Typical slab model: one direction contains large vacuum, often >= 15 Å
        # and clearly larger than in-plane lattice constants.
        return bool((s[2] >= 15.0) and (s[2] >= 1.8 * max(s[0], s[1])))

    def _find_out_dir(self, work_abacus: Path) -> Path:
        cand = work_abacus / "OUT.ABACUS"
        if cand.exists() and cand.is_dir():
            return cand
        outs = [p for p in work_abacus.glob("OUT.*") if p.is_dir()]
        if not outs:
            raise FileNotFoundError("未找到 ABACUS 输出目录（OUT.* 或 OUT.ABACUS）")
        outs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return outs[0]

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

    def _write_pyatb_input(
        self,
        dst: Path,
        nspin: int,
        fermi_ev: float,
        hr: str,
        sr: str,
        rr: str,
        lat0: float,
        lv: np.ndarray,
        occ_band: int,
        omega_min: float,
        omega_max: float,
        domega: float,
        eta: float,
        grid: str,
    ):
        content = f"""INPUT_PARAMETERS
{{
nspin {nspin}
package ABACUS
fermi_energy {fermi_ev}
fermi_energy_unit eV
HR_route {hr}
SR_route {sr}
rR_route {rr}
HR_unit Ry
rR_unit Bohr
}}
LATTICE
{{
lattice_constant {lat0}
lattice_constant_unit Bohr
lattice_vector
{lv[0,0]} {lv[0,1]} {lv[0,2]}
{lv[1,0]} {lv[1,1]} {lv[1,2]}
{lv[2,0]} {lv[2,1]} {lv[2,2]}
}}
OPTICAL_CONDUCTIVITY
{{
 occ_band {occ_band}
 omega {omega_min} {omega_max}
 domega {domega}
 eta {eta}
 grid {grid}
}}
"""
        dst.write_text(content, encoding="utf-8")

    def _read_dielectric_tensor(self, real_dat: Path, imag_dat: Path):
        real = np.loadtxt(str(real_dat), comments="#")
        imag = np.loadtxt(str(imag_dat), comments="#")
        e = real[:, 0]
        eps1_xx, eps1_yy, eps1_zz = real[:, 1], real[:, 5], real[:, 9]
        eps2_xx, eps2_yy, eps2_zz = imag[:, 1], imag[:, 5], imag[:, 9]
        return e, eps1_xx, eps1_yy, eps1_zz, eps2_xx, eps2_yy, eps2_zz

    def _visible_band(self, ax):
        bands = [
            (1.65, 1.95, "#d73027"),
            (1.95, 2.15, "#fc8d59"),
            (2.15, 2.45, "#fee08b"),
            (2.45, 2.75, "#d9ef8b"),
            (2.75, 3.00, "#91cf60"),
            (3.00, 3.15, "#74add1"),
            (3.15, 3.26, "#4575b4"),
        ]
        for x0, x1, c in bands:
            ax.axvspan(x0, x1, color=c, alpha=0.14, zorder=0)

    def _style_ax(self, ax, xlabel=None, ylabel=None, xlim=(0.0, 8.0), y0=True):
        if xlabel:
            ax.set_xlabel(xlabel, fontsize=12)
        if ylabel:
            ax.set_ylabel(ylabel, fontsize=12)
        if xlim:
            ax.set_xlim(*xlim)
        if y0:
            ymin, ymax = ax.get_ylim()
            ax.set_ylim(0.0, ymax if ymax > 0 else 1.0)
        ax.tick_params(direction="in", top=False, right=False, length=4, width=1.0, labelsize=10)
        ax.minorticks_off()
        for spine in ax.spines.values():
            spine.set_linewidth(1.1)

    def _plot_dielectric(self, out_dir: Path, e, eps1_xx, eps1_yy, eps1_zz, eps2_xx, eps2_yy, eps2_zz, layered: bool = True):
        fig, axes = plt.subplots(2, 1, figsize=(5.2, 6.2), sharex=True)
        ax1, ax2 = axes
        self._visible_band(ax1)
        self._visible_band(ax2)
        zz_ls = "--" if layered else "-"
        zz_lw = 1.8 if layered else 2.2
        ax1.plot(e, eps2_xx, lw=2.2, label=r"$E \parallel x$")
        ax1.plot(e, eps2_yy, lw=2.2, label=r"$E \parallel y$")
        ax1.plot(e, eps2_zz, lw=zz_lw, ls=zz_ls, label=r"$E \parallel z$")
        self._style_ax(ax1, ylabel=r"$\varepsilon_2(\omega)$", xlim=(0.0, 8.0), y0=True)
        ax1.legend(loc="upper right", ncol=3, frameon=False, fontsize=10, handlelength=2.0, borderaxespad=0.2)

        ax2.plot(e, eps1_xx, lw=2.2, label=r"$E \parallel x$")
        ax2.plot(e, eps1_yy, lw=2.2, label=r"$E \parallel y$")
        ax2.plot(e, eps1_zz, lw=zz_lw, ls=zz_ls, label=r"$E \parallel z$")
        self._style_ax(ax2, xlabel="Photon energy (eV)", ylabel=r"$\varepsilon_1(\omega)$", xlim=(0.0, 8.0), y0=True)
        fig.tight_layout(pad=0.8)
        png = out_dir / "dielectric_eps.png"
        fig.savefig(png, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return png

    def _plot_absorption(self, out_dir: Path, e, alpha_xx, alpha_yy, alpha_zz, alpha_unit: str, layered: bool = True):
        fig, ax = plt.subplots(figsize=(5.2, 4.3))
        self._visible_band(ax)
        scale = 1e5 if alpha_unit == "cm-1" else 1e7
        unit_label = r"$\times 10^5$ cm$^{-1}$" if alpha_unit == "cm-1" else r"$\times 10^7$ m$^{-1}$"
        zz_ls = "--" if layered else "-"
        zz_lw = 1.8 if layered else 2.2
        ax.plot(e, alpha_xx / scale, lw=2.2, label=r"$E \parallel x$")
        ax.plot(e, alpha_yy / scale, lw=2.2, label=r"$E \parallel y$")
        ax.plot(e, alpha_zz / scale, lw=zz_lw, ls=zz_ls, label=r"$E \parallel z$")
        self._style_ax(ax, xlabel="Photon energy (eV)", ylabel=rf"$\alpha(\omega)$ ({unit_label})", xlim=(0.0, 8.0), y0=True)
        ax.legend(loc="upper right", ncol=3, frameon=False, fontsize=10, handlelength=2.0, borderaxespad=0.2)
        fig.tight_layout(pad=0.7)
        png = out_dir / "absorption_alpha.png"
        fig.savefig(png, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return png

    def _plot_triptych(self, out_dir: Path, e, alpha_xx, alpha_yy, alpha_zz, n_xx, n_yy, n_zz, R_xx, R_yy, R_zz, k_xx, k_yy, k_zz, alpha_unit: str, layered: bool = True):
        fig, axes = plt.subplots(2, 2, figsize=(9.2, 7.2), sharex=True)
        labels = ["(a)", "(b)", "(c)", "(d)"]
        scale = 1e5 if alpha_unit == "cm-1" else 1e7
        unit_label = r"$\times 10^5$ cm$^{-1}$" if alpha_unit == "cm-1" else r"$\times 10^7$ m$^{-1}$"
        panels = [
            (axes[0,0], alpha_xx/scale, alpha_yy/scale, alpha_zz/scale, rf"$\alpha(\omega)$ ({unit_label})"),
            (axes[0,1], n_xx, n_yy, n_zz, r"$n(\omega)$"),
            (axes[1,0], R_xx, R_yy, R_zz, r"$R(\omega)$"),
            (axes[1,1], k_xx, k_yy, k_zz, r"$k(\omega)$"),
        ]
        handles = None
        zz_ls = "--" if layered else "-"
        zz_lw = 1.8 if layered else 2.2
        for idx, (ax, yx, yy, yz, ylabel) in enumerate(panels):
            self._visible_band(ax)
            h1, = ax.plot(e, yx, lw=2.2, label=r"$E \parallel x$")
            h2, = ax.plot(e, yy, lw=2.2, label=r"$E \parallel y$")
            h3, = ax.plot(e, yz, lw=zz_lw, ls=zz_ls, label=r"$E \parallel z$")
            if handles is None:
                handles = [h1, h2, h3]
            self._style_ax(ax, xlabel="Photon energy (eV)", ylabel=ylabel, xlim=(0.0, 8.0), y0=True)
            ax.text(0.03, 0.95, labels[idx], transform=ax.transAxes, va="top", ha="left", fontsize=12)
        fig.legend(handles, [r"$E \parallel x$", r"$E \parallel y$", r"$E \parallel z$"], loc="upper center", ncol=3, frameon=False, fontsize=11, handlelength=2.2, bbox_to_anchor=(0.5, 0.985))
        fig.tight_layout(rect=(0, 0, 1, 0.95), pad=0.8)
        png = out_dir / "optical_tensor_triptych.png"
        fig.savefig(png, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return png

    def _postprocess(self, out_dir: Path, real_dat: Path, imag_dat: Path, alpha_unit: str, average_diagonal: bool, layered: bool = True):
        e, eps1_xx, eps1_yy, eps1_zz, eps2_xx, eps2_yy, eps2_zz = self._read_dielectric_tensor(real_dat, imag_dat)

        def derive(eps1, eps2):
            abs_eps = np.sqrt(np.clip(eps1**2 + eps2**2, 0.0, None))
            n = np.sqrt(np.clip((abs_eps + eps1) / 2.0, 0.0, None))
            k = np.sqrt(np.clip((abs_eps - eps1) / 2.0, 0.0, None))
            hbar_ev_s = 6.582119569e-16
            omega = e / hbar_ev_s
            c_m_s = 2.99792458e8
            alpha_m = 2.0 * omega * k / c_m_s
            alpha = alpha_m / 100.0 if alpha_unit == "cm-1" else alpha_m
            R = ((n - 1.0) ** 2 + k**2) / ((n + 1.0) ** 2 + k**2)
            return n, k, alpha, R

        n_xx, k_xx, alpha_xx, R_xx = derive(eps1_xx, eps2_xx)
        n_yy, k_yy, alpha_yy, R_yy = derive(eps1_yy, eps2_yy)
        n_zz, k_zz, alpha_zz, R_zz = derive(eps1_zz, eps2_zz)

        cols = [e, eps1_xx, eps1_yy, eps1_zz, eps2_xx, eps2_yy, eps2_zz,
                n_xx, n_yy, n_zz, k_xx, k_yy, k_zz, R_xx, R_yy, R_zz,
                alpha_xx, alpha_yy, alpha_zz]
        header = ["energy_eV","eps1_xx","eps1_yy","eps1_zz","eps2_xx","eps2_yy","eps2_zz",
                  "n_xx","n_yy","n_zz","k_xx","k_yy","k_zz","R_xx","R_yy","R_zz",
                  f"alpha_xx_{alpha_unit.replace('-', '')}", f"alpha_yy_{alpha_unit.replace('-', '')}", f"alpha_zz_{alpha_unit.replace('-', '')}"]
        if average_diagonal:
            eps1_avg = (eps1_xx + eps1_yy + eps1_zz) / 3.0
            eps2_avg = (eps2_xx + eps2_yy + eps2_zz) / 3.0
            n_avg, k_avg, alpha_avg, R_avg = derive(eps1_avg, eps2_avg)
            cols.extend([eps1_avg, eps2_avg, n_avg, k_avg, R_avg, alpha_avg])
            header.extend(["eps1_avg","eps2_avg","n_avg","k_avg","R_avg",f"alpha_avg_{alpha_unit.replace('-', '')}"])
        csv_path = out_dir / "optical_summary.csv"
        np.savetxt(csv_path, np.column_stack(cols), delimiter=",", header=",".join(header), comments="")

        eps_png = self._plot_dielectric(out_dir, e, eps1_xx, eps1_yy, eps1_zz, eps2_xx, eps2_yy, eps2_zz, layered=layered)
        alpha_png = self._plot_absorption(out_dir, e, alpha_xx, alpha_yy, alpha_zz, alpha_unit, layered=layered)
        triptych_png = self._plot_triptych(out_dir, e, alpha_xx, alpha_yy, alpha_zz, n_xx, n_yy, n_zz, R_xx, R_yy, R_zz, k_xx, k_yy, k_zz, alpha_unit, layered=layered)
        return csv_path, eps_png, alpha_png, triptych_png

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
            if name.endswith("000000"):
                score += 5
            candidates.append((score, p.stat().st_mtime, p))

        # also search one layer deeper, which is common for ...abacus_prepare.../000000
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

    def _safe_rel(self, path: Path, cwd: Path) -> str:
        return os.path.relpath(str(path), str(cwd))

    # ---------------- tool entry ----------------
    def call(self, kwargs):
        cwd = Path(os.getcwd())
        args = kwargs.get("args") or {}

        note = str(args.get("note", "absorption"))
        abacus_inputs_dir = args.get("abacus_inputs_dir")

        n_cpu = int(args.get("n_cpu", self.CPU))
        n_gpu = int(args.get("n_gpu", self.GPU))
        mpi_mode = int(args.get("mpi_mode", 1))
        pyatb_n_cpu = int(args.get("pyatb_n_cpu", n_cpu))
        allow_oversubscribe = bool(int(args.get("allow_oversubscribe", 0)))
        auto_downscale = bool(int(args.get("auto_downscale", 1)))
        overwrite_workdir = bool(int(args.get("overwrite_workdir", 1)))
        slots = self._detect_slots()

        if auto_downscale and (not allow_oversubscribe):
            if n_cpu > slots:
                print(f"[WARN] Requested n_cpu={n_cpu} > available slots={slots}; downscale to {slots}")
                n_cpu = slots
            if pyatb_n_cpu > slots:
                print(f"[WARN] Requested pyatb_n_cpu={pyatb_n_cpu} > available slots={slots}; downscale to {slots}")
                pyatb_n_cpu = slots

        omega_min = float(args.get("omega_min", 0.0))
        omega_max = float(args.get("omega_max", 30.0))
        domega = float(args.get("domega", 0.01))
        eta = float(args.get("eta", 0.1))
        grid = str(args.get("grid", "20 20 20"))

        occ_band_user = args.get("occ_band")
        fermi_user = args.get("fermi_energy_ev")
        average_diagonal = bool(int(args.get("average_diagonal", 1)))
        alpha_unit = str(args.get("alpha_unit", "cm-1"))

        resolved_src: Optional[Path] = None
        if abacus_inputs_dir:
            p = Path(str(abacus_inputs_dir)).expanduser()
            if not p.is_absolute():
                p = (cwd / p).resolve()
            else:
                p = p.resolve()
            if p.exists() and p.is_dir():
                resolved_src = p
            else:
                raise FileNotFoundError(f"abacus_inputs_dir 不存在或不可用: {p}")
        else:
            resolved_src = self._discover_ready_inputs_dir(cwd)

        if resolved_src is None:
            poscar = cwd / "POSCAR"
            checked = sorted(cwd.glob("POSCAR_checked*"))
            if poscar.exists() or checked:
                msg = (
                    "当前目录仅检测到结构文件（POSCAR / POSCAR_checked），尚未发现准备好的 ABACUS 输入目录。"
                    "请先调用 L1 包装工具或上游输入生成工具，再执行本 L2 光吸收内核。"
                )
                print(msg)
                kwargs["tool_data"] = {
                    "status": "need_abacus_prepare",
                    "work_dir": None,
                    "abacus_inputs_dir": None,
                }
                kwargs["stdout"] = msg
                return
            raise FileNotFoundError("未找到可用的 abacus_inputs_dir，且当前目录中也没有可识别的结构文件")

        if not (resolved_src / "INPUT").exists():
            raise FileNotFoundError(f"输入目录缺少 INPUT: {resolved_src}")
        if not (resolved_src / "STRU").exists():
            raise FileNotFoundError(f"输入目录缺少 STRU: {resolved_src}")

        work_root = cwd / f"optical_absorption_{note}"
        if overwrite_workdir and work_root.exists():
            shutil.rmtree(work_root)
        work_root.mkdir(parents=True, exist_ok=True)

        work_abacus = work_root / "abacus"
        self._copy_inputs_dir(resolved_src, work_abacus)

        inp = work_abacus / "INPUT"
        self._ensure_flag_1(inp, "out_mat_hs2")
        self._ensure_flag_1(inp, "out_mat_r")
        self._ensure_flag_1(inp, "out_chg")

        setting_abacus_calc_env(n_cpu=n_cpu, n_gpu=n_gpu, mpi_mode=mpi_mode)

        print("\n### Step 1/3: Running ABACUS SCF ...")
        # 单卡 GPU 的场景下，通常直接运行 abacus，而不是 mpirun 单卡。
        if n_gpu >= 1:
            rc, out, err = self._run("bash -lc 'export OMP_NUM_THREADS=1; abacus'", cwd=work_abacus)
        elif mpi_mode == 0 or n_cpu <= 1:
            rc, out, err = self._run("bash -lc 'export OMP_NUM_THREADS=1; abacus'", cwd=work_abacus)
        else:
            mpirun_prefix = self._mpirun_cmd(n_cpu, allow_oversubscribe, slots)
            rc, out, err = self._run(f"bash -lc 'export OMP_NUM_THREADS=1; {mpirun_prefix} abacus'", cwd=work_abacus)

        (work_root / "abacus_stdout.log").write_text(out, encoding="utf-8")
        (work_root / "abacus_stderr.log").write_text(err, encoding="utf-8")
        if rc != 0:
            raise RuntimeError(f"ABACUS 运行失败（code={rc}）。请查看 abacus_stderr.log")

        out_dir = self._find_out_dir(work_abacus)
        run_logs = sorted(out_dir.glob("running*.log"), key=lambda p: p.stat().st_mtime)
        if not run_logs:
            run_logs = sorted([Path(p) for p in glob.glob(str(out_dir / "running*.log"))])
        if not run_logs:
            raise FileNotFoundError("未找到 running*.log，无法解析 occ_band / fermi_energy")
        running_log = run_logs[-1]

        occ_auto, fermi_auto = self._parse_occ_and_fermi(running_log)
        occ_band = int(occ_band_user) if occ_band_user is not None else (occ_auto or 0)
        fermi_ev = float(fermi_user) if fermi_user is not None else fermi_auto

        if occ_band <= 0:
            raise RuntimeError("无法解析 occ_band（也可在参数里手动指定 occ_band）")
        if fermi_ev is None:
            raise RuntimeError("无法解析 fermi_energy（也可在参数里手动指定 fermi_energy_ev）")

        print(f"- occ_band = {occ_band}")
        print(f"- fermi_energy (eV) = {fermi_ev}")

        stru = work_abacus / "STRU"
        lat0, lv = self._read_lat0_and_vectors(stru)

        print("\n### Step 2/3: Running pyatb ...")
        work_pyatb = work_root / "pyatb_OpticConductivity"
        work_pyatb.mkdir(parents=True, exist_ok=True)

        data_files = sorted(out_dir.glob("data*"), key=lambda p: p.name)
        if not data_files:
            raise FileNotFoundError("未在 OUT 目录找到 data* 矩阵文件（请确认 out_mat_hs2/out_mat_r/out_chg 已开启）")
        for f in data_files:
            shutil.copy2(f, work_pyatb / f.name)

        hr = sorted([p for p in work_pyatb.glob("data-HR*")], key=lambda p: p.name)
        sr = sorted([p for p in work_pyatb.glob("data-SR*")], key=lambda p: p.name)
        rr = sorted([p for p in work_pyatb.glob("data-rR*")], key=lambda p: p.name)
        if not hr or not sr or not rr:
            raise FileNotFoundError("缺少 HR/SR/rR 文件，无法生成 pyatb Input")

        txt_inp = inp.read_text(encoding="utf-8", errors="ignore")
        m_spin = re.search(r"^\s*nspin\s+(\d+)", txt_inp, flags=re.I | re.M)
        nspin = int(m_spin.group(1)) if m_spin else 1

        self._write_pyatb_input(
            dst=work_pyatb / "Input",
            nspin=nspin,
            fermi_ev=float(fermi_ev),
            hr=hr[0].name,
            sr=sr[0].name,
            rr=rr[0].name,
            lat0=lat0,
            lv=lv,
            occ_band=occ_band,
            omega_min=omega_min,
            omega_max=omega_max,
            domega=domega,
            eta=eta,
            grid=grid,
        )

        if mpi_mode == 0 or pyatb_n_cpu <= 1:
            rc2, out2, err2 = self._run("bash -lc 'export OMP_NUM_THREADS=1; pyatb'", cwd=work_pyatb)
        else:
            rc2, out2, err2 = self._run(
                f"bash -lc 'export OMP_NUM_THREADS=1; {self._mpirun_cmd(pyatb_n_cpu, allow_oversubscribe, slots)} pyatb'",
                cwd=work_pyatb,
            )
        (work_root / "pyatb_stdout.log").write_text(out2, encoding="utf-8")
        (work_root / "pyatb_stderr.log").write_text(err2, encoding="utf-8")
        if rc2 != 0:
            raise RuntimeError(f"pyatb 运行失败（code={rc2}）。请查看 pyatb_stderr.log")

        diel_real = work_pyatb / "Out" / "Optical_Conductivity" / "dielectric_function_real_part.dat"
        diel_imag = work_pyatb / "Out" / "Optical_Conductivity" / "dielectric_function_imag_part.dat"
        if not diel_real.exists() or not diel_imag.exists():
            raise FileNotFoundError("未找到 dielectric_function_*_part.dat（请确认 pyatb 正常输出）")

        print("\n### Step 3/3: Post-processing absorption ...")
        csv_path, eps_png, alpha_png, triptych_png = self._postprocess(work_root, diel_real, diel_imag, alpha_unit, average_diagonal)

        rel_work_root = self._safe_rel(work_root, cwd)
        rel_resolved_src = self._safe_rel(resolved_src, cwd)
        print("\n### 光吸收计算完成\n")
        print(f"工作目录: {rel_work_root}")
        print("关键输出：")
        print(f"- 输入目录 : {rel_resolved_src}")
        print(f"- 介电函数: {self._safe_rel(diel_real, cwd)}")
        print(f"- 介电函数: {self._safe_rel(diel_imag, cwd)}")
        print(f"- 汇总 CSV : {self._safe_rel(csv_path, cwd)}")
        print(f"- 图像     : {self._safe_rel(eps_png, cwd)}")
        print(f"- 图像     : {self._safe_rel(alpha_png, cwd)}")
        print(f"- 图像     : {self._safe_rel(triptych_png, cwd)}")
        print("图像说明：")
        print("- dielectric_eps.png     : 介电函数分量图：上图为介电函数虚部 ε2(ω)，下图为实部 ε1(ω)，展示 xx / yy / zz 方向分量及其色散差异。")
        print("- absorption_alpha.png   : 吸收系数分量图：展示 αxx、αyy、αzz 随光子能量的变化，可直接比较吸收边位置、峰值强度和各向异性。")
        print("- optical_tensor_triptych.png : 光学常数总览图：四个子图依次给出吸收系数 α、折射率 n、反射率 R 和消光系数 k 的 xx / yy / zz 分量。")

        kwargs["tool_data"] = {
            "status": "ok",
            "abacus_inputs_dir": rel_resolved_src,
            "work_dir": rel_work_root,
            "dielectric_real": self._safe_rel(diel_real, cwd),
            "dielectric_imag": self._safe_rel(diel_imag, cwd),
            "summary_csv": self._safe_rel(csv_path, cwd),
            "eps_png": self._safe_rel(eps_png, cwd),
            "alpha_png": self._safe_rel(alpha_png, cwd),
            "triptych_png": self._safe_rel(triptych_png, cwd),
        }
        try:
            register_path(self, kwargs, "inputs_dir", rel_resolved_src)
        except Exception:
            pass
        register_path(self, kwargs, "work_dir", rel_work_root)

    def inputShow(self, **kwargs):
        return (
            f"开始进行基于 ABACUS + pyatb 的 L2 光吸收计算，输入参数为 {kwargs.get('args', {})}。"
            "该工具要求上游已经准备好 ABACUS 输入目录；如仅有 POSCAR，请优先调用 L1 包装工具。"
        )

    def outputShow(self, kwargs):
        files: List[str] = []
        td = kwargs.get("tool_data", {}) or {}
        wd = td.get("work_dir")
        if wd and os.path.exists(wd):
            for rel in [
                "abacus_stdout.log",
                "abacus_stderr.log",
                "pyatb_stdout.log",
                "pyatb_stderr.log",
            ]:
                p = str(Path(wd) / rel)
                if os.path.exists(p):
                    files.append(p)
            for key in ["dielectric_real", "dielectric_imag", "summary_csv", "eps_png", "alpha_png", "triptych_png"]:
                rel = td.get(key)
                if rel and os.path.exists(rel):
                    files.append(rel)
        return f"{kwargs.get('stdout', '')}", files

    def summary(self, kwargs):
        report = "stdout: " + kwargs.get("stdout", "") + "\n" + "stderr: " + kwargs.get("stderr", "") + "\n"
        return (
            "ABACUS 光吸收 L2 内核执行情况：" + report +
            "请总结任务是否成功、提炼关键输出文件，并在失败时指出是 prepare 阶段缺失还是 ABACUS/pyatb 运行失败。"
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
    parser = argparse.ArgumentParser(description="Run ABACUS optical absorption L2 kernel in standalone mode.")
    parser.add_argument("--abacus_inputs_dir", default=os.environ.get("abacus_inputs_dir"))
    parser.add_argument("--note", default=os.environ.get("note", "absorption"))
    parser.add_argument("--n_cpu", type=int, default=int(os.environ.get("n_cpu", 6)))
    parser.add_argument("--n_gpu", type=int, default=int(os.environ.get("n_gpu", 1)))
    parser.add_argument("--mpi_mode", type=int, default=int(os.environ.get("mpi_mode", 1)))
    parser.add_argument("--pyatb_n_cpu", type=int, default=int(os.environ.get("pyatb_n_cpu", 6)))
    parser.add_argument("--omega_min", type=float, default=float(os.environ.get("omega_min", 0.0)))
    parser.add_argument("--omega_max", type=float, default=float(os.environ.get("omega_max", 30.0)))
    parser.add_argument("--domega", type=float, default=float(os.environ.get("domega", 0.01)))
    parser.add_argument("--eta", type=float, default=float(os.environ.get("eta", 0.1)))
    parser.add_argument("--grid", default=os.environ.get("grid", "20 20 20"))
    parser.add_argument("--occ_band", type=int, default=None)
    parser.add_argument("--fermi_energy_ev", type=float, default=None)
    parser.add_argument("--average_diagonal", type=int, default=int(os.environ.get("average_diagonal", 1)))
    parser.add_argument("--alpha_unit", default=os.environ.get("alpha_unit", "cm-1"))
    ns = parser.parse_args()
    kwargs = {"args": {k: v for k, v in vars(ns).items() if v is not None}}
    tool = abacus_worker_absorption_pyatb()
    tool.call(kwargs)
