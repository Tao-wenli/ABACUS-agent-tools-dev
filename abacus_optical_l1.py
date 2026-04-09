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


class abacus_optical(Tool, calltype="python"):
    """
    ABACUS 光吸收 L1 包装工具。

    目标：让用户可以从结构文件（POSCAR / POSCAR_checked）直接发起光吸收计算，
    底层保持“先 prepare，再调用 L2 光吸收 worker”的分层结构。

    L1 做的事：
    1) 接收 stru_file 或现成 abacus_inputs_dir。
    2) 若没有 abacus_inputs_dir，则自动发现并调用上游 prepare 工具。
    3) 从 prepare 工具结果中提取 abacus_inputs_dir。
    4) 调用 L2 工具 abacus_worker_absorption_pyatb 执行 ABACUS + pyatb 计算。

    Args:
        stru_file (str, optional): 结构文件路径。未提供时默认尝试 POSCAR 或 POSCAR_checked*。
        abacus_inputs_dir (str, optional): 已准备好的 ABACUS 输入目录。提供后跳过 prepare。
        note (str, optional): 任务备注。默认值为 "optical_absorption"。
        job_type (str, optional): 上游 prepare 的任务类型。默认值为 "scf"。
        lcao (int, optional): 是否使用 LCAO 基组。0 表示否，1 表示是。默认值为 1。
        afm (int, optional): 是否使用 AFM 初猜。0 表示否，1 表示是。默认值为 0。
        soc (int, optional): 是否打开 SOC。0 表示否，1 表示是。默认值为 0。
        dftu (int, optional): 是否打开 DFT+U。0 表示否，1 表示是。默认值为 0。
        nspin (int, optional): 自旋设置。默认值为 1。
        init_mag (dict, optional): 按元素设置的初始磁矩。默认值为空字典。
        dft_functional (str, optional): exchange-correlation 泛函设置。
        ecutwfc (float, optional): 平面波截断能。
        scf_thr (float, optional): SCF 收敛阈值。
        scf_nmax (int, optional): SCF 最大步数。
        smearing_method (str, optional): 展宽方法。
        smearing_sigma (float, optional): 展宽参数。
        mixing_type (str, optional): 电荷混合方法。
        kspacing (float, optional): K 点间距。
        n_cpu (int, optional): ABACUS 使用的 CPU 核数。默认值为 6。
        n_gpu (int, optional): 使用的 GPU 数。默认值为 1。
        mpi_mode (int, optional): 是否启用 MPI。0 表示否，1 表示是。默认值为 1。
        pyatb_n_cpu (int, optional): pyatb 使用的 CPU 核数。默认情况下跟随 n_cpu。
        omega_min (float, optional): 光谱下限，单位 eV。默认值为 0.0。
        omega_max (float, optional): 光谱上限，单位 eV。默认值为 30.0。
        domega (float, optional): 能量步长，单位 eV。默认值为 0.01。
        eta (float, optional): 展宽参数，单位 eV。默认值为 0.1。
        grid (str, optional): k 网格。例如 "20 20 20"。默认值为 "20 20 20"。
        prepare_tool_file (str, optional): 显式指定上游 prepare 工具脚本路径。
        prepare_tool_class (str, optional): 显式指定上游 prepare 工具类名。
        l2_tool_file (str, optional): 显式指定 L2 工具脚本路径。默认情况下使用同目录 abacus_optical_l2.py。
    """

    DISPLAY_NAME = "ABACUS光吸收性质计算工具"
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
        """
        参数定义（用于 adam-cli 的静态检查 / UI 参数表单）。

        这个 L1 工具主要做参数透传与编排：
        - prepare 阶段参数会透传给上游 prepare 工具
        - 光吸收核心参数会透传给 L2（abacus_worker_absorption_pyatb）

        因为 L1 不是最终计算内核，这里优先复用 L2 的参数定义（若 L2 提供 argsDefine）。
        若 L2 不提供，则返回一个最小可用的参数列表，避免“没有参数定义”的告警。
        """
        # 1) 优先复用 L2 的定义
        try:
            l2_cls = self._load_l2_class()
            l2_tool = l2_cls()
            if hasattr(l2_tool, "argsDefine"):
                return l2_tool.argsDefine()
        except Exception:
            pass

        # 2) 兜底：最小参数定义（不影响运行，主要用于静态检查/展示）
        return [
            {"name": "stru_file", "type": "str", "required": False, "default": "", "desc": "结构文件路径；未提供时默认尝试 POSCAR/POSCAR_checked*"},
            {"name": "abacus_inputs_dir", "type": "str", "required": False, "default": "", "desc": "已 prepare 好的 ABACUS 输入目录；提供则跳过 prepare"},
            {"name": "note", "type": "str", "required": False, "default": "optical_absorption", "desc": "任务备注/输出目录名"},

            # 资源与并行（透传给 L2）
            {"name": "n_cpu", "type": "int", "required": False, "default": self.CPU, "desc": "ABACUS CPU 核数"},
            {"name": "n_gpu", "type": "int", "required": False, "default": self.GPU, "desc": "GPU 数（多数情况下 pyatb 不需要）"},
            {"name": "mpi_mode", "type": "int", "required": False, "default": 1, "desc": "是否使用 MPI（0/1）"},
            {"name": "pyatb_n_cpu", "type": "int", "required": False, "default": "", "desc": "pyatb 核数（默认同 n_cpu）"},

            # pyatb 光学参数（透传给 L2）
            {"name": "omega_min", "type": "float", "required": False, "default": 0.0, "desc": "eV，默认 0"},
            {"name": "omega_max", "type": "float", "required": False, "default": 30.0, "desc": "eV，默认 30"},
            {"name": "domega", "type": "float", "required": False, "default": 0.01, "desc": "eV，默认 0.01"},
            {"name": "eta", "type": "float", "required": False, "default": 0.1, "desc": "eV，默认 0.1"},
            {"name": "grid", "type": "str", "required": False, "default": "20 20 20", "desc": "k 网格，如 '20 20 20'"},

            # 显式指定 prepare/L2（可选）
            {"name": "prepare_tool_file", "type": "str", "required": False, "default": "", "desc": "上游 prepare 工具脚本路径（自动发现失败时用）"},
            {"name": "prepare_tool_class", "type": "str", "required": False, "default": "", "desc": "上游 prepare 工具类名"},
            {"name": "l2_tool_file", "type": "str", "required": False, "default": "", "desc": "L2 工具脚本路径（默认同目录 abacus_optical_l2.py 或 abacus_optical.py）"},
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
        # 优先选 LEVEL 更低 / DISPLAY_NAME 非空的类
        candidates.sort(key=lambda c: (getattr(c, "LEVEL", 99), 0 if getattr(c, "DISPLAY_NAME", None) else 1))
        return candidates[0]

    def _load_l2_class(self, explicit_pyfile: Optional[str] = None) -> Type[Tool]:
        here = Path(__file__).resolve().parent
        if explicit_pyfile:
            return self._load_tool_class_from_file(Path(explicit_pyfile).resolve(), "abacus_worker_absorption_pyatb")

        # 先尝试同目录固定文件名
        fixed = here / "abacus_optical_l2.py"
        if fixed.exists():
            return self._load_tool_class_from_file(fixed, "abacus_worker_absorption_pyatb")

        # 再尝试 import 名称（兼容部署后直接纳入 PYTHONPATH）
        try:
            mod = importlib.import_module("abacus_optical_l2")
            cls = getattr(mod, "abacus_worker_absorption_pyatb")
            return cls
        except Exception:
            pass

        # 最后退回到当前旧文件名 abacus_optical.py（若你把 L2 直接替换原文件）
        fallback = here / "abacus_optical.py"
        if fallback.exists():
            return self._load_tool_class_from_file(fallback, "abacus_worker_absorption_pyatb")
        raise ImportError("未找到 L2 工具脚本（abacus_optical_l2.py / abacus_optical.py）")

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
        if "光吸收" in name or "pyatb" in name:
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
            if pyfile.name in {Path(__file__).name, "abacus_optical_l2.py"}:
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
        note = str(args.get("note", "optical_absorption"))
        prepare_args: Dict[str, Any] = {
            "stru_file": os.path.relpath(str(stru_file), os.getcwd()),
            "note": str(args.get("prepare_note", f"{note}_inputs")),
            "job_type": args.get("job_type", "scf"),
            "lcao": args.get("lcao", 1),
            "afm": args.get("afm", 0),
            "soc": args.get("soc", 0),
            "dftu": args.get("dftu", 0),
            "nspin": args.get("nspin", 1),
            "init_mag": args.get("init_mag", {}),
        }

        # 常见 prepare 参数：只在用户显式提供时透传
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

        # 某些 L1 prepare 工具把“lcao”作为布尔开关，某些则认 basis_type
        if "basis_type" in args and args["basis_type"] is not None and "lcao" not in prepare_args:
            prepare_args["lcao"] = 1 if str(args["basis_type"]).lower() == "lcao" else 0
        return prepare_args

    def _extract_abacus_inputs_dir(self, prepare_kwargs: Dict[str, Any]) -> Optional[str]:
        td = prepare_kwargs.get("tool_data") or {}
        for key in ["abacus_inputs_dir", "inputs_dir", "work_dir"]:
            v = td.get(key)
            if isinstance(v, str) and v:
                p = Path(v)
                if p.exists() and p.is_dir() and (p / "INPUT").exists() and (p / "STRU").exists():
                    return v

        # 一些 prepare 工具只在 stdout 里写路径，这里做兜底解析
        stdout = prepare_kwargs.get("stdout", "") or ""
        m = re.search(r"([0-9]{6,}\.[^\s/]*abacus_prepare[^\s]*/\d{6})", stdout)
        if m:
            cand = m.group(1)
            p = Path(cand)
            if p.exists() and p.is_dir() and (p / "INPUT").exists() and (p / "STRU").exists():
                return cand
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
        note = str(args.get("note", "optical_absorption"))

        # 1) 先决定输入目录：若用户已给 abacus_inputs_dir，则直接跳过 prepare
        abacus_inputs_dir = args.get("abacus_inputs_dir")
        prepare_tool_name = None
        prepare_inputs_dir = None

        if abacus_inputs_dir:
            p = Path(str(abacus_inputs_dir)).expanduser()
            if not p.is_absolute():
                p = (cwd / p).resolve()
            else:
                p = p.resolve()
            if not p.exists() or not p.is_dir():
                raise FileNotFoundError(f"abacus_inputs_dir 不存在或不可用: {p}")
            prepare_inputs_dir = os.path.relpath(str(p), str(cwd))
        else:
            stru_file = self._resolve_stru_file(cwd, args)
            if stru_file is None:
                raise FileNotFoundError("既未提供 abacus_inputs_dir，也未在当前目录找到 stru_file / POSCAR / POSCAR_checked*")

            prepare_cls, prepare_pyfile = self._discover_prepare_tool_class(
                explicit_pyfile=args.get("prepare_tool_file"),
                explicit_class_name=args.get("prepare_tool_class"),
            )
            prepare_tool_name = getattr(prepare_cls, "DISPLAY_NAME", prepare_cls.__name__)
            print(f"\n### Step 1/2: 调用上游 prepare 工具 ...")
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

        # 2) 调用 L2 光吸收计算内核
        l2_cls = self._load_l2_class(explicit_pyfile=args.get("l2_tool_file"))
        l2_tool = l2_cls()
        l2_args = dict(args)
        l2_args["abacus_inputs_dir"] = abacus_inputs_dir
        l2_args.setdefault("note", note)

        print("\n### Step 2/2: 调用 L2 光吸收内核 ...")
        l2_kwargs: Dict[str, Any] = {"args": l2_args}
        l2_tool.call(l2_kwargs)

        # 3) 汇总 tool_data
        l2_td = l2_kwargs.get("tool_data") or {}
        merged_td = dict(l2_td)
        if prepare_inputs_dir and "abacus_inputs_dir" not in merged_td:
            merged_td["abacus_inputs_dir"] = prepare_inputs_dir
        if prepare_tool_name:
            merged_td["prepare_tool"] = prepare_tool_name
        kwargs["tool_data"] = merged_td

        # 注册路径（L2 里一般已注册 work_dir；这里补注册 inputs_dir，方便链式调用）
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
            f"开始进行 ABACUS 光吸收性质计算（L1 包装工具），输入参数为 {kwargs.get('args', {})}。"
            "若当前只有 POSCAR，本工具会先自动调用同工具箱中的上游 prepare 工具生成 ABACUS 输入目录，"
            "再调用 L2 光吸收内核。"
        )

    def outputShow(self, kwargs):
        # 直接复用 L2 的输出展示逻辑（若 L2 存在）
        try:
            l2_cls = self._load_l2_class(explicit_pyfile=(kwargs.get("args") or {}).get("l2_tool_file"))
            l2_tool = l2_cls()
            return l2_tool.outputShow(kwargs)
        except Exception:
            return f"{kwargs.get('stdout', '')}", []

    def summary(self, kwargs):
        report = "stdout: " + kwargs.get("stdout", "") + "\n" + "stderr: " + kwargs.get("stderr", "") + "\n"
        return (
            "ABACUS 光吸收 L1 包装工具执行情况：" + report +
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
