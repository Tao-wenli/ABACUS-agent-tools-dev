
from adam_community.tool import Tool
import os
import glob
from pathlib import Path
from typing import Dict, Any
from utils.env_setting import setting_abacus_calc_env
from utils.path_registry import register_path

class abacus_worker_scf(Tool, calltype="python"):
    """
    用于执行ABACUS单点能(自洽场，SCF)计算的L2工具，该工具可从准备好的ABACUS计算任务输入出发，开展单点能计算任务。
    
    Args:
        abacus_inputs_dir (str) : [PATH_REQUIRED] 必需。 ABACUS计算任务目录，其中至少需要包含ABACUS的输入文件INPUT, STRU, KPT，以及赝势和轨道文件，这些文件通过ABACUS输入文件生成器准备好。
        note (str): 必需。由AI命名的任务备注，用于标识本次执行的具体任务点（例如"Fe_scf"）。
        n_cpu (int, optional): 可选，默认值为6；当设置了n_gpu时，建议设为n_gpu*6。
        n_gpu (Literal[0,1], optional): 可选，GPU卡数，默认值为1；0表示CPU模式。除非用户要求，不开启多卡并行若使用GPU并行，建议n_cpu设置为`n_gpu*6`。
        mpi_mode (Literal[0, 1], optional): 可选，MPI并行开关，默认值为1。1启用MPI并行，0仅OpenMP并行。
    
    Raises:
        FileNotFoundError: 如果ABACUS计算任务目录不存在，或者目录下没有必要的文件（如INPUT, STRU, KPT等）。
        ImportError: 如果缺少abacus-agent-tools相关依赖。
        RuntimeError: 如果ABACUS计算任务执行失败或返回错误。
    """
    DISPLAY_NAME = "ABACUS自洽场(SCF)计算工具"
    CONDA_ENV = 'abacus-env'
    NETWORK = False
    collection_name = "ABACUS"
    PARTITION = "gpu"
    CPU = 6
    GPU = 1
    MEM_PER_CPU = 4000
    SIF = "abacus:1.0.5"
    LEVEL = 2
    
    def call(self, kwargs):
        try:
            from abacusagent.modules.submodules.scf import abacus_calculation_scf
        except ImportError as e:
            raise ImportError("Cannot properly import modules from abacus-agent-tools, please check !") from e
        
        cwd = os.getcwd()
        

        abacus_inputs_dir = kwargs["args"].get("abacus_inputs_dir")
        n_cpu = kwargs['args'].get('n_cpu', self.CPU)
        n_gpu = kwargs['args'].get('n_gpu', self.GPU)
        mpi_mode = kwargs['args'].get('mpi_mode', 1)
        
        if not abacus_inputs_dir:
            raise FileNotFoundError("必须提供有效的ABACUS计算任务目录")
        abacus_inputs_dir_used = Path(abacus_inputs_dir).absolute()
        if not abacus_inputs_dir_used.exists() or not abacus_inputs_dir_used.is_dir():
            raise FileNotFoundError(f"ABACUS计算任务目录不存在或不可用：{str(abacus_inputs_dir_used)}")
        
        setting_abacus_calc_env(n_cpu=n_cpu, n_gpu=n_gpu, mpi_mode=mpi_mode)
        
        scf_results = abacus_calculation_scf(
            abacus_inputs_dir=abacus_inputs_dir_used
        )
        
        if not isinstance(scf_results, dict):
            raise RuntimeError("SCF计算返回结果格式不合法")
        if scf_results.get("message"):
            raise RuntimeError(str(scf_results["message"]))
        if "scf_work_dir" not in scf_results:
            raise RuntimeError("SCF计算返回缺少必要字段scf_work_dir")
        
        scf_work_dir = scf_results["scf_work_dir"]
        normal_end = scf_results.get("normal_end", False)
        converge = scf_results.get("converge", False)
        energy = scf_results.get("energy", None)
        total_time = scf_results.get("total_time", None)
        
        rel_scf_work_dir = os.path.relpath(str(scf_work_dir), cwd)
        
        print("\n### ABACUS SCF 计算报告")
        print(f"**工作目录**: {rel_scf_work_dir}")
        
        # Create status table
        print("\n#### 计算状态\n")
        print("| 指标 | 数值 |")
        print("| :--- | :--- |")
        print(f"| 正常结束 | {'是' if normal_end else '否'} |")
        print(f"| 是否收敛 | {'是' if converge else '否'} |")
        if energy is not None:
            print(f"| 最终能量 | {energy:.6f} eV |")
        if total_time is not None:
            print(f"| 总耗时 | {total_time:.2f} s |")
            
        # Warnings section
        warnings = []
        if not normal_end:
            warnings.append("Calculation did not end normally.")
        if not converge:
            warnings.append("Calculation did not converge.")
            
        if warnings:
            print("\n#### ⚠️ Warnings")
            for w in warnings:
                print(f"- {w}")

        print("\nKey output files are available in the file list below.")
        
        kwargs['tool_data'] = {
            "scf_work_dir": rel_scf_work_dir
        }
        os.chdir(cwd)
        register_path(self, kwargs, 'work_dir', rel_scf_work_dir)
        register_path(self, kwargs, 'outputs_dir', os.path.join(rel_scf_work_dir, 'OUT.ABACUS'))
    
    def inputShow(self, **kwargs):
        return f"开展ABACUS自洽场(SCF)计算任务，任务输入参数为{kwargs['args']}，该任务计算需要一定时间，用户可以新开一个对话窗口执行其他任务。"
    
    def outputShow(self, kwargs):
        files = []
        tool_data = kwargs.get('tool_data', {})
        if tool_data.get('scf_work_dir') and os.path.exists(tool_data.get('scf_work_dir')):
            scf_work_dir = tool_data.get('scf_work_dir')
            abacus_log_file = os.path.join(scf_work_dir, 'abacus.log')
            if os.path.exists(abacus_log_file):
                files.append(abacus_log_file)
            abacus_out_dir = os.path.join(scf_work_dir, 'OUT.ABACUS')
            if os.path.exists(abacus_out_dir):
                running_log_files = glob.glob(os.path.join(abacus_out_dir, 'running_*.log'))
                files.extend([p for p in running_log_files if os.path.exists(p)])
        return f"{kwargs['stdout']}", files
    
    def summary(self, kwargs):
        report = "stdout: " + kwargs["stdout"] + "\n" + "stderr: " + kwargs["stderr"] + "\n"
        return f"ABACUS SCF计算任务执行情况：{report}，请你总结任务完成情况，提炼展示关键信息，并与用户进行对话沟通下一步细节！"
    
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
