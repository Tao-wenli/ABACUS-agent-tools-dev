from adam_community.tool import Tool
import os
import glob
import json
from pathlib import Path
from typing import Dict, Any, List, Literal
from utils.env_setting import setting_abacus_calc_env
from utils.path_registry import register_path
from utils.atom_selection import load_selected_atoms

class abacus_worker_vacancy(Tool, calltype="python"):
    """
    计算空位形成能的 L2 工具。该工具从完整结构出发，计算指定索引位置的原子形成空位的形成能。使用该工具计算空位形成能时，无需额外进行空位缺陷建模。

    Args:
        abacus_inputs_dir (str): [PATH_REQUIRED] 必需。 ABACUS计算任务输入目录。
        note (str): 必需。由AI命名的任务备注，用于标识本次执行的具体任务点（例如 "Fe_vacancy"）。
        vacancy_index_file (str): [PATH_REQUIRED] 必需。包含空位原子索引的JSON文件路径（由 stru_basic_selector 生成）。由于只需要一个空位，将优先使用文件中的第一个原子索引。
        supercell (List[int], optional): 可选，超胞矩阵，默认[1,1,1]。
        force_thr_ev (float, optional): 可选，结构优化力阈值(eV/Å)，默认0.01。
        stress_thr (float, optional): 可选，结构优化应力阈值(kbar)，默认1。
        n_cpu (int, optional): 可选，CPU数量，默认6。
        n_gpu (int, optional): 可选，GPU数量，默认1。为0表示CPU模式。
        mpi_mode (Literal[0,1], optional): 并行模式，1为MPI并行，0为仅OpenMP，默认1。

    Raises:
        FileNotFoundError: 当输入目录不存在或缺少必要文件时。
        ImportError: 缺少依赖库或环境未正确安装。
        RuntimeError: 计算失败或结果缺失。
    """

    DISPLAY_NAME = "ABACUS 空位形成能计算工具"
    CONDA_ENV = 'abacus-env'
    NETWORK = False
    collection_name = "ABACUS"
    PARTITION = "gpu"
    CPU = 6
    GPU = 1
    MEM_PER_CPU = 4000
    LEVEL = 2
    SIF = "abacus:1.0.5"

    def call(self, kwargs):
        try:
            from abacustest.lib_model.comm import check_abacus_inputs
            from abacustest.lib_model.model_017_vacancy import prepare_vacancy_jobs, postprocess_vacancy
            from abacusagent.modules.util.comm import generate_work_path, link_abacusjob, run_abacus
        except ImportError as e:
            raise ImportError("Cannot properly import modules from abacus-agent-tools, please check !") from e

        cwd = os.getcwd()
        
        abacus_inputs_dir = kwargs['args'].get('abacus_inputs_dir')
        supercell = kwargs['args'].get('supercell', [1, 1, 1])
        vacancy_index_file = kwargs['args'].get('vacancy_index_file')
        
        vacancy_index = 1
        try:
            indices = load_selected_atoms(vacancy_index_file, required=True)
            if not indices:
                 raise ValueError("No atoms found in selection file")
            if len(indices) > 1:
                print(f"Warning: Multiple atoms found in selection file ({indices}). Using the first one for vacancy calculation.")
            vacancy_index = indices[0]
        except ValueError as e:
            if str(e) == "Atom selection file path is required.":
                raise ValueError("必须提供 vacancy_index_file 参数")
            raise e
        except Exception as e:
            raise RuntimeError(f"Failed to read vacancy index from file {vacancy_index_file}: {e}")

        force_thr_ev_arg = kwargs['args'].get('force_thr_ev', None)
        stress_thr_arg = kwargs['args'].get('stress_thr', None)
        n_cpu = kwargs['args'].get('n_cpu', self.CPU)
        n_gpu = kwargs['args'].get('n_gpu', self.GPU)
        mpi_mode = kwargs['args'].get('mpi_mode', 1)

        setting_abacus_calc_env(n_cpu=n_cpu, n_gpu=n_gpu, mpi_mode=mpi_mode)

        if not abacus_inputs_dir:
            raise FileNotFoundError("必须提供有效的ABACUS计算任务目录")
        abacus_inputs_dir_used = Path(abacus_inputs_dir).absolute()
        if not abacus_inputs_dir_used.exists() or not abacus_inputs_dir_used.is_dir():
            raise FileNotFoundError(f"ABACUS计算任务目录不存在或不可用：{str(abacus_inputs_dir_used)}")
        is_valid, msg = check_abacus_inputs(abacus_inputs_dir_used)
        if not is_valid:
            raise RuntimeError(f"ABACUS输入校验失败：{msg}")

        work_path = Path(generate_work_path()).absolute()
        original_inputs_dir = os.path.join(work_path, "original_inputs")
        ref_dir = os.path.join(work_path, "ref_element")
        link_abacusjob(src=abacus_inputs_dir_used, dst=original_inputs_dir, copy_files=['INPUT', 'STRU'])

        force_thr_ev = None
        stress_thr_kbar = None
        if force_thr_ev_arg is not None:
            try:
                force_thr_ev = float(force_thr_ev_arg)
            except Exception:
                raise ValueError(f"force_thr_ev参数非法：{force_thr_ev_arg}")
        if stress_thr_arg is not None:
            try:
                stress_thr_kbar = float(stress_thr_arg)
            except Exception:
                raise ValueError(f"stress_thr参数非法：{stress_thr_arg}")

        if force_thr_ev is None:
            force_thr_ev = 0.01
        if stress_thr_kbar is None:
            stress_thr_kbar = 1.0

        # Note: 
        # 本工具选择直接调用abacustest.lib_model.model_017_vacancy中的prepare_vacancy_jobs和postprocess_vacancy，
        # 而不是调用abacus-agent-tools中的abacus_cal_vacancy_formation_energy。
        # 这是为了允许用户自定义原子受力收敛标准(force_thr_ev)和晶格应力收敛标准(stress_thr_kbar)，
        # 而不是被限制在abacus_cal_vacancy_formation_energy提供的预设计算级别(relax_precision)中。
        # Note: 
        # 本工具选择直接调用abacustest.lib_model.model_017_vacancy中的prepare_vacancy_jobs和postprocess_vacancy，
        # 而不是调用abacus-agent-tools中的abacus_cal_vacancy_formation_energy。
        # 这是为了允许用户自定义原子受力收敛标准(force_thr_ev)和晶格应力收敛标准(stress_thr_kbar)，
        # 而不是被限制在abacus_cal_vacancy_formation_energy提供的预设计算级别(relax_precision)中。
        job_dirs = prepare_vacancy_jobs(
            [original_inputs_dir],
            supercell=supercell,
            vacancy_indices=[vacancy_index],
            cal_reference=True,
            ref_dir=ref_dir,
            max_step=100,
            force_thr_ev=float(force_thr_ev),
            stress_thr_kbar=float(stress_thr_kbar)
            )

        run_abacus(job_dirs)
        results, _ = postprocess_vacancy(jobs=[original_inputs_dir], ref_dir=ref_dir)
        full_return_dict = results[list(results.keys())[0]]
        returned_keys = ['vac_formation_energy', 'supercell_job_relax_converge', 'defect_supercell_job_relax_converge']
        result = {k: full_return_dict[k] for k in returned_keys}
        result['work_path'] = Path(work_path).absolute()

        if not isinstance(result, dict):
            raise RuntimeError("空位形成能计算返回结果格式不合法")
        if 'vac_formation_energy' not in result:
            msg = result.get('message', '未知错误')
            raise RuntimeError(f"空位形成能计算失败：{msg}")

        rel_work = os.path.relpath(str(result.get('work_path', result.get('supercell_jobpath', ''))), cwd) if result.get('work_path', None) or result.get('supercell_jobpath', None) else None
        kwargs['tool_data'] = {
            'vacancy_formation_energy': result['vac_formation_energy'],
            'work_path': rel_work
        }
        
        print("\n### ABACUS 空位形成能报告\n")
        if rel_work:
             print(f"**工作目录**: {rel_work}")
             
        print("\n#### 计算结果\n")
        print("| 指标 | 数值 |")
        print("| :--- | :--- |")
        print(f"| 形成能 | **{result['vac_formation_energy']} eV** |")
        print(f"| 超胞结构优化 | {result.get('supercell_job_relax_converge', 'N/A')} |")
        print(f"| 缺陷结构优化 | {result.get('defect_supercell_job_relax_converge', 'N/A')} |\n")
        
        if rel_work:
            os.chdir(cwd)
            register_path(self, kwargs, 'work_dir', rel_work)

    def inputShow(self, **kwargs):
        return f"开始空位形成能计算，输入参数：{kwargs['args']}。将构建超胞、优化结构并评估形成能；支持设置force_thr_ev/stress_thr，未提供则使用默认0.01/1。"

    def outputShow(self, kwargs):
        files = []
        tool_data = kwargs.get('tool_data', {})
        if tool_data.get('work_path') and os.path.exists(tool_data.get('work_path')):
            work = tool_data.get('work_path')
            abacus_log_file = os.path.join(work, 'abacus.log')
            if os.path.exists(abacus_log_file):
                files.append(abacus_log_file)
            abacus_out_dir = os.path.join(work, 'OUT.ABACUS')
            if os.path.exists(abacus_out_dir):
                running_log_files = glob.glob(os.path.join(abacus_out_dir, 'running_*.log'))
                files.extend([p for p in running_log_files if os.path.exists(p)])
        return f"{kwargs['stdout']}", files

    def summary(self, kwargs):
        report = "stdout: " + kwargs["stdout"] + "\n" + "stderr: " + kwargs["stderr"] + "\n"
        return f"空位形成能计算执行情况：{report}，请你总结形成能计算进展，提炼展示关键信息，提醒用户查看结果并继续后续ABACUS计算任务。"

    def resAlloc(self, kwargs):
        n_cpu = kwargs['args'].get('n_cpu', self.CPU)
        n_gpu = kwargs['args'].get('n_gpu', self.GPU)
        mem_per_cpu = kwargs['args'].get('mem_per_cpu', self.MEM_PER_CPU)
        partition = kwargs['args'].get('partition', self.PARTITION)
        kwargs['tip'] = f"Hardware: {n_cpu} CPU，{n_gpu} GPU, {mem_per_cpu} MB MEM each CPU。"
        return {
            "CPU": n_cpu, 
            "MEM_PER_CPU": mem_per_cpu, 
            "GPU": n_gpu, 
            "PARTITION": partition
            }
