from __future__ import annotations

from adam_community.tool import Tool

import importlib
import importlib.util
import inspect
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Type

from utils.path_registry import register_path


class abacus_magnetism(Tool, calltype="python"):
    """
    ABACUS 磁性 / 交错磁候选分析 L1 包装工具。

    目标：让用户可以从结构文件（POSCAR / POSCAR_checked）直接发起“磁性 / 交错磁候选分析”，
    但底层仍然保持“先 prepare，再调用 L2 磁性 worker”的清晰分层。

    L1 做的事：
    1) 接收 stru_file（或现成 abacus_inputs_dir）。
    2) 若没有 abacus_inputs_dir，则在同一工具箱目录中自动发现并调用“上游 prepare 工具”。
    3) 从 prepare 工具的 tool_data 中拿到 abacus_inputs_dir。
    4) 调用同目录下的 L2 工具 abacus_worker_magnetism_pyatb 真正执行 ABACUS + pyatb 分析。

    Args:
        stru_file (str, optional): 结构文件路径；未提供时默认尝试 POSCAR 或 POSCAR_checked*。
        abacus_inputs_dir (str, optional): 已准备好的 ABACUS 输入目录；提供后跳过 prepare。
        abacus_outputs_dir (str, optional): 已有 SCF 输出目录；提供后可直接复用结果进入磁矩总结和画图。
        note (str, optional): 任务备注，默认 magnetism。
        nspin (int, optional): 自旋设置，磁性体系通常为 2。
        afm (int, optional): 是否使用 AFM 初猜，0 或 1。
        soc (int, optional): 是否打开 SOC，0 或 1。
        dftu (int, optional): 是否打开 DFT+U，0 或 1。
        init_mag (str, optional): 元素级初始磁矩，建议传 JSON 字符串。
        site_magmoms (str, optional): 按原子设置初始磁矩，建议传 JSON 字符串或列表字符串。
        n_cpu (int, optional): ABACUS CPU 核数。
        n_gpu (int, optional): GPU 数。
        mpi_mode (int, optional): 是否启用 MPI，0 或 1。
        pyatb_n_cpu (int, optional): pyatb CPU 核数。
        reuse_existing_scf (int, optional): 若已有 SCF 输出，是否跳过重算并直接总结/画图，0 或 1。
        kmesh_2d (str, optional): 二维 k 网格，例如 "51 51 1"。
        band_index (int, optional): 指定分析 band 序号。
        auto_select_band (int, optional): 是否自动选择 band，0 或 1。
        band_offset (int, optional): 自动选带基础上的偏移量。
        fermi_energy_ev (float, optional): 费米能，单位 eV。
        plot_mode (str, optional): 绘图模式。
        total_mag_tol (float, optional): 判断总磁矩接近 0 的阈值。
        min_abs_mag (float, optional): 判断存在局域磁性的最小绝对磁矩阈值。
        split_threshold_ev (float, optional): 判断自旋劈裂显著的阈值，单位 eV。
        prepare_tool_file (str, optional): 上游 prepare 工具脚本路径。
        prepare_tool_class (str, optional): 上游 prepare 工具类名。
        l2_tool_file (str, optional): L2 工具脚本路径，默认同目录 abacus_magnetism_l2.py。

    """

    DISPLAY_NAME = "ABACUS磁性与交错磁候选分析工具"
    CONDA_ENV = "abacus-env"
    NETWORK = False
    collection_name = "ABACUS"
    PARTITION = "gpu"
    CPU = 6
    GPU = 1
    MEM_PER_CPU = 4000
    SIF = "abacus:1.0.5"
    LEVEL = 1


    def argsDefine(self):
        return [
            {"name": "stru_file", "type": "str", "required": False, "default": "", "desc": "结构文件路径；未提供时默认尝试 POSCAR/POSCAR_checked*"},
            {"name": "abacus_inputs_dir", "type": "str", "required": False, "default": "", "desc": "已 prepare 好的 ABACUS 输入目录；提供则跳过 prepare"},
            {"name": "abacus_outputs_dir", "type": "str", "required": False, "default": "", "desc": "已有 SCF 输出目录；提供后优先复用结果并直接进入磁矩总结/画图"},
            {"name": "note", "type": "str", "required": False, "default": "magnetism", "desc": "任务备注/输出目录名"},
            {"name": "nspin", "type": "int", "required": False, "default": 2, "desc": "自旋极化设置；磁性体系通常设为 2"},
            {"name": "afm", "type": "int", "required": False, "default": 0, "desc": "是否使用 AFM 初猜（0/1）"},
            {"name": "soc", "type": "int", "required": False, "default": 0, "desc": "是否打开 SOC（0/1）"},
            {"name": "init_mag", "type": "str", "required": False, "default": "", "desc": "按元素设置初始磁矩，建议传 JSON 字符串，如 {\"Cr\": 3, \"O\": 0}"},
            {"name": "site_magmoms", "type": "str", "required": False, "default": "", "desc": "按原子设置初始磁矩，如 '{\"3\":3.0,\"4\":-3.0}' 或 '[0,0,3,-3]'"},
            {"name": "n_cpu", "type": "int", "required": False, "default": self.CPU, "desc": "ABACUS CPU 核数"},
            {"name": "n_gpu", "type": "int", "required": False, "default": self.GPU, "desc": "GPU 数"},
            {"name": "mpi_mode", "type": "int", "required": False, "default": 1, "desc": "是否使用 MPI（0/1）"},
            {"name": "pyatb_n_cpu", "type": "int", "required": False, "default": 1, "desc": "pyatb 核数（默认 1，优先低并行）"},
            {"name": "reuse_existing_scf", "type": "int", "required": False, "default": 1, "desc": "若已有 SCF 输出，是否跳过重算并直接总结/画图（0/1）"},
            {"name": "kmesh_2d", "type": "str", "required": False, "default": "51 51 1", "desc": "二维 k 网格，如 '51 51 1'"},
            {"name": "band_index", "type": "int", "required": False, "default": 10, "desc": "指定分析 band 序号；默认 10"},
            {"name": "auto_select_band", "type": "int", "required": False, "default": 0, "desc": "是否自动选择靠近费米能的 band（0/1）"},
            {"name": "band_offset", "type": "int", "required": False, "default": 0, "desc": "在自动选带基础上的偏移量"},
            {"name": "fermi_energy_ev", "type": "float", "required": False, "default": 0.0, "desc": "费米能（eV）；默认 0"},
            {"name": "plot_mode", "type": "str", "required": False, "default": "splitting", "desc": "绘图模式，默认 splitting"},
            {"name": "total_mag_tol", "type": "float", "required": False, "default": 0.01, "desc": "判断总磁矩接近 0 的阈值"},
            {"name": "min_abs_mag", "type": "float", "required": False, "default": 0.1, "desc": "判断体系存在局域磁性的最小绝对磁矩阈值"},
            {"name": "split_threshold_ev", "type": "float", "required": False, "default": 0.01, "desc": "判断自旋劈裂显著的阈值（eV）"},
            {"name": "prepare_tool_file", "type": "str", "required": False, "default": "", "desc": "上游 prepare 工具脚本路径（自动发现失败时用）"},
            {"name": "prepare_tool_class", "type": "str", "required": False, "default": "", "desc": "上游 prepare 工具类名"},
            {"name": "l2_tool_file", "type": "str", "required": False, "default": "", "desc": "L2 工具脚本路径（默认同目录 abacus_magnetism_l2.py）"},
        ]

    # ---------------- generic dynamic loading ----------------
    def _import_module_from_file(self, pyfile: Path, module_name_hint: str):
        spec = importlib.util.spec_from_file_location(module_name_hint, str(pyfile))
        if spec is None or spec.loader is None:
            raise ImportError(f"无法从文件加载模块: {pyfile}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name_hint] = module
        spec.loader.exec_module(module)
        return module

    def _load_tool_class_from_file(
        self,
        pyfile: Path,
        preferred_class_name: Optional[str] = None,
    ) -> Type[Tool]:
        module = self._import_module_from_file(pyfile, f"_abacus_tool_{pyfile.stem}")
        from adam_community.tool import Tool as ToolBase

        if preferred_class_name and hasattr(module, preferred_class_name):
            cls = getattr(module, preferred_class_name)
            if inspect.isclass(cls) and issubclass(cls, ToolBase):
                return cls
            raise TypeError(f"{preferred_class_name} 不是合法 Tool 类: {pyfile}")

        candidates = []
        for _, obj in inspect.getmembers(module, inspect.isclass):
            if obj is ToolBase:
                continue
            if issubclass(obj, ToolBase):
                candidates.append(obj)
        if not candidates:
            raise ImportError(f"文件中未找到 Tool 子类: {pyfile}")
        candidates.sort(key=lambda c: (getattr(c, "LEVEL", 99), 0 if getattr(c, "DISPLAY_NAME", None) else 1))
        return candidates[0]

    def _load_l2_class(self, explicit_pyfile: Optional[str] = None) -> Type[Tool]:
        here = Path(__file__).resolve().parent
        if explicit_pyfile:
            return self._load_tool_class_from_file(Path(explicit_pyfile).resolve(), "abacus_worker_magnetism_pyatb")

        fixed = here / "abacus_magnetism_l2.py"
        if fixed.exists():
            return self._load_tool_class_from_file(fixed, "abacus_worker_magnetism_pyatb")

        try:
            mod = importlib.import_module("abacus_magnetism_l2")
            cls = getattr(mod, "abacus_worker_magnetism_pyatb")
            return cls
        except Exception:
            pass

        fallback = here / "abacus_magnetism.py"
        if fallback.exists() and fallback.resolve() != Path(__file__).resolve():
            return self._load_tool_class_from_file(fallback, "abacus_worker_magnetism_pyatb")
        raise ImportError("未找到 L2 工具脚本（abacus_magnetism_l2.py）")

    # ---------------- path / discovery helpers ----------------
    def _resolve_stru_file(self, cwd: Path, args: Dict[str, Any]) -> Optional[Path]:
        raw = args.get("stru_file")
        if raw:
            p = Path(str(raw)).expanduser()
            if not p.is_absolute():
                p = (cwd / p).resolve()
            else:
                p = p.resolve()
            if p.exists():
                return p
            raise FileNotFoundError(f"stru_file 不存在: {p}")

        poscar = cwd / "POSCAR"
        if poscar.exists():
            return poscar
        checked = sorted(cwd.glob("POSCAR_checked*"), key=lambda p: p.stat().st_mtime, reverse=True)
        if checked:
            return checked[0]
        return None

    def _score_prepare_tool(self, cls: Type[Tool], pyfile: Path) -> int:
        name = f"{cls.__name__} {getattr(cls, 'DISPLAY_NAME', '')} {inspect.getdoc(cls) or ''} {pyfile.name}".lower()
        score = 0
        if "磁性" in name or "optical" in name or "spin_density" in name or "pyatb" in name:
            score -= 100
        if "计算任务" in name:
            score += 40
        if "输入文件生成" in name:
            score += 35
        if "prepare" in name:
            score += 30
        if "input" in name:
            score += 15
        if "structure" in name or "stru" in name:
            score += 10
        if getattr(cls, "LEVEL", 99) == 1:
            score += 10
        return score

    def _discover_prepare_tool_class(
        self,
        explicit_pyfile: Optional[str] = None,
        explicit_class_name: Optional[str] = None,
    ) -> Tuple[Type[Tool], Path]:
        if explicit_pyfile:
            pyfile = Path(explicit_pyfile).expanduser().resolve()
            return self._load_tool_class_from_file(pyfile, explicit_class_name), pyfile

        here = Path(__file__).resolve().parent
        candidates: List[Tuple[int, Path, Type[Tool]]] = []
        for pyfile in sorted(here.glob("*.py")):
            if pyfile.name in {Path(__file__).name, "abacus_magnetism_l2.py"}:
                continue
            try:
                cls = self._load_tool_class_from_file(pyfile, explicit_class_name)
            except Exception:
                continue
            score = self._score_prepare_tool(cls, pyfile)
            if score <= 0:
                continue
            candidates.append((score, pyfile, cls))

        if not candidates:
            raise ImportError(
                "未能在当前 ABACUS 工具箱目录自动发现 prepare 工具。"
                "请通过 prepare_tool_file / prepare_tool_class 显式指定你现有的上游输入生成工具。"
            )

        candidates.sort(key=lambda x: x[0], reverse=True)
        _, pyfile, cls = candidates[0]
        return cls, pyfile

    def _build_prepare_args(self, args: Dict[str, Any], stru_file: Path) -> Dict[str, Any]:
        note = str(args.get("note", "magnetism"))
        prepare_args: Dict[str, Any] = {
            "stru_file": os.path.relpath(str(stru_file), os.getcwd()),
            "note": str(args.get("prepare_note", f"{note}_inputs")),
            "job_type": args.get("job_type", "scf"),
            "lcao": args.get("lcao", 1),
            "afm": args.get("afm", 0),
            "soc": args.get("soc", 0),
            "dftu": args.get("dftu", 0),
            "nspin": args.get("nspin", 2),
            "init_mag": args.get("init_mag", {}),
            "site_magmoms": args.get("site_magmoms", ""),
        }
        for key in [
            "dft_functional",
            "ecutwfc",
            "scf_thr",
            "scf_nmax",
            "smearing_method",
            "smearing_sigma",
            "mixing_type",
            "kspacing",
            "kpt_file",
            "gamma_only",
            "pseudo_dir",
            "orb_dir",
            "pseudo_suffix",
            "orb_suffix",
            "symmetry",
            "basis_type",
            "n_cpu",
            "n_gpu",
            "mpi_mode",
            "mem_per_cpu",
            "partition",
        ]:
            if key in args and args[key] is not None:
                prepare_args[key] = args[key]
        if "basis_type" in args and args["basis_type"] is not None and "lcao" not in prepare_args:
            prepare_args["lcao"] = 1 if str(args["basis_type"]).lower() == "lcao" else 0
        return prepare_args


    def _resolve_leaf_inputs_dir(self, p: Path) -> Optional[Path]:
        p = p.resolve()
        if p.is_dir() and (p / "INPUT").exists() and (p / "STRU").exists():
            return p
        if not p.exists() or not p.is_dir():
            return None
        for pat in ["000000", "*", "*/*"]:
            for sub in sorted(p.glob(pat)):
                if sub.is_dir() and (sub / "INPUT").exists() and (sub / "STRU").exists():
                    return sub.resolve()
        return None

    def _extract_abacus_inputs_dir(self, prepare_kwargs: Dict[str, Any]) -> Optional[str]:
        td = prepare_kwargs.get("tool_data") or {}
        for key in ["abacus_inputs_dir", "inputs_dir", "work_dir"]:
            v = td.get(key)
            if isinstance(v, str) and v:
                p = self._resolve_leaf_inputs_dir(Path(v))
                if p is not None:
                    return str(p)

        stdout = prepare_kwargs.get("stdout", "") or ""
        m = re.search(r"([0-9]{6,}\.[^\s/]*abacus_prepare[^\s]*/\d{6})", stdout)
        if m:
            cand = m.group(1)
            p = self._resolve_leaf_inputs_dir(Path(cand))
            if p is not None:
                return str(p)
        return None

    def _delegate_prepare(self, prepare_cls: Type[Tool], prepare_args: Dict[str, Any]) -> Dict[str, Any]:
        prepare_tool = prepare_cls()
        prepare_kwargs: Dict[str, Any] = {"args": prepare_args}
        prepare_tool.call(prepare_kwargs)
        return prepare_kwargs

    # ---------------- tool entry ----------------
    def call(self, kwargs):
        cwd = Path(os.getcwd())
        args = kwargs.get("args") or {}
        note = str(args.get("note", "magnetism"))

        abacus_inputs_dir = args.get("abacus_inputs_dir")
        abacus_outputs_dir = args.get("abacus_outputs_dir")
        prepare_tool_name = None
        prepare_inputs_dir = None

        if abacus_outputs_dir:
            l2_cls = self._load_l2_class(explicit_pyfile=args.get("l2_tool_file"))
            l2_tool = l2_cls()
            l2_args = dict(args)
            l2_args.setdefault("note", note)
            l2_kwargs: Dict[str, Any] = {"args": l2_args}
            l2_tool.call(l2_kwargs)
            kwargs["tool_data"] = dict(l2_kwargs.get("tool_data") or {})
            return

        if abacus_inputs_dir:
            p = Path(str(abacus_inputs_dir)).expanduser()
            if not p.is_absolute():
                p = (cwd / p).resolve()
            else:
                p = p.resolve()
            if not p.exists() or not p.is_dir():
                raise FileNotFoundError(f"abacus_inputs_dir 不存在或不可用: {p}")
            rp = self._resolve_leaf_inputs_dir(p)
            if rp is None:
                raise FileNotFoundError(f"abacus_inputs_dir 中未找到 INPUT/STRU: {p}")
            prepare_inputs_dir = os.path.relpath(str(rp), str(cwd))
            abacus_inputs_dir = prepare_inputs_dir
        else:
            stru_file = self._resolve_stru_file(cwd, args)
            if stru_file is None:
                raise FileNotFoundError("既未提供 abacus_inputs_dir，也未在当前目录找到 stru_file / POSCAR / POSCAR_checked*")

            prepare_cls, prepare_pyfile = self._discover_prepare_tool_class(
                explicit_pyfile=args.get("prepare_tool_file"),
                explicit_class_name=args.get("prepare_tool_class"),
            )
            prepare_tool_name = getattr(prepare_cls, "DISPLAY_NAME", prepare_cls.__name__)
            print("\n### Step 1/2: 调用上游 prepare 工具 ...")
            print(f"- prepare_tool : {prepare_tool_name}")
            print(f"- prepare_file : {prepare_pyfile.name}")
            print(f"- stru_file    : {os.path.relpath(str(stru_file), str(cwd))}")

            prepare_args = self._build_prepare_args(args, stru_file)
            prepare_kwargs = self._delegate_prepare(prepare_cls, prepare_args)
            extracted = self._extract_abacus_inputs_dir(prepare_kwargs)
            if not extracted:
                raise RuntimeError(
                    "上游 prepare 工具已执行，但未能从其 tool_data / stdout 中提取 abacus_inputs_dir。"
                    "请检查该 prepare 工具是否返回了 tool_data['abacus_inputs_dir']。"
                )
            prepare_inputs_dir = extracted
            abacus_inputs_dir = extracted
            print(f"- prepared abacus_inputs_dir : {prepare_inputs_dir}")

        l2_cls = self._load_l2_class(explicit_pyfile=args.get("l2_tool_file"))
        l2_tool = l2_cls()
        l2_args = dict(args)
        l2_args["abacus_inputs_dir"] = abacus_inputs_dir
        l2_args.setdefault("note", note)

        print("\n### Step 2/2: 调用 L2 磁性 / 交错磁候选内核 ...")
        l2_kwargs: Dict[str, Any] = {"args": l2_args}
        l2_tool.call(l2_kwargs)

        l2_td = l2_kwargs.get("tool_data") or {}
        merged_td = dict(l2_td)
        if prepare_inputs_dir and "abacus_inputs_dir" not in merged_td:
            merged_td["abacus_inputs_dir"] = prepare_inputs_dir
        if prepare_tool_name:
            merged_td["prepare_tool"] = prepare_tool_name
        kwargs["tool_data"] = merged_td

        if merged_td.get("abacus_inputs_dir"):
            try:
                register_path(self, kwargs, "inputs_dir", merged_td["abacus_inputs_dir"])
            except Exception:
                pass
        if merged_td.get("work_dir"):
            try:
                register_path(self, kwargs, "work_dir", merged_td["work_dir"])
            except Exception:
                pass

    def inputShow(self, **kwargs):
        return (
            f"开始进行 ABACUS 磁性 / 交错磁候选分析（L1 包装工具），输入参数为 {kwargs.get('args', {})}。"
            "若当前只有 POSCAR，本工具会先自动调用同工具箱中的上游 prepare 工具生成 ABACUS 输入目录，"
            "再调用 L2 磁性内核。"
        )

    def outputShow(self, kwargs):
        try:
            l2_cls = self._load_l2_class(explicit_pyfile=(kwargs.get("args") or {}).get("l2_tool_file"))
            l2_tool = l2_cls()
            return l2_tool.outputShow(kwargs)
        except Exception:
            return f"{kwargs.get('stdout', '')}", []

    def summary(self, kwargs):
        report = "stdout: " + kwargs.get("stdout", "") + "\n" + "stderr: " + kwargs.get("stderr", "") + "\n"
        return (
            "ABACUS 磁性 / 交错磁候选分析 L1 包装工具执行情况：" + report +
            "请总结 prepare 是否成功、是否顺利进入 L2 计算，以及最终关键输出文件。"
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
