from adam_community.tool import Tool
import os
import glob
from pathlib import Path
from typing import Dict, Any, List, Literal

from utils.env_setting import setting_abacus_calc_env
from utils.path_registry import register_path

class abacus_basic_runner(Tool, calltype = 'python'):
    """
    用于在 ABACUS 计算输入目录下直接运行 ABACUS 计算的 L1 工具。计算所得的标准输出将存储在abacus.log文件夹内，计算所得的各种计算结果文件将存储在OUT.ABACUS文件夹中。本计算器的优先级较低，仅在没有其他L2工具完成ABACUS计算任务时，或者用户指定使用该工具时使用。
        
    Args:
        abacus_inputs_dir (str): [PATH_REQUIRED] 必需。 ABACUS计算任务的路径，包含输入文件INPUT, STRU等。
        note (str): 必需。由AI命名的任务备注，用于标识本次执行的具体任务点（例如 "Fe_run"）。
        n_cpu (int, optional): 可选，默认值为6；当设置了n_gpu时，建议设为n_gpu*6。
        n_gpu (Literal[0,1], optional): 可选，GPU卡数，默认值为1；0表示CPU模式。除非用户要求，不开启多卡并行
        mpi_mode (Literal[0, 1], optional): 可选，MPI并行开关，默认值为1。1启用MPI并行，0仅OpenMP并行。
        
    Raises:
        RuntimeError: 如果在使用abacus执行计算任务时出现错误。
    """
    DISPLAY_NAME = "ABACUS计算执行工具"
    CONDA_ENV = 'abacus-env'
    NETWORK = False
    collection_name = "ABACUS"
    PARTITION = "gpu"
    CPU = 6
    GPU = 1
    SIF = "abacus:1.0.5"
    MEM_PER_CPU = 4000
    LEVEL = 1
    
    def call(self, kwargs):
        try:
            from abacusagent.modules.util.comm import run_abacus
        except ImportError as e:
            raise ImportError("Cannot properly import modules from abacus-agent-tools, please check !") from e
        
        cwd = os.getcwd()
        

        abacus_inputs_dir = kwargs['args'].get('abacus_inputs_dir')
        n_cpu = kwargs['args'].get('n_cpu', self.CPU)
        n_gpu = kwargs['args'].get('n_gpu', self.GPU)
        mpi_mode = kwargs['args'].get('mpi_mode', 1)
        
        # 统一资源设置
        setting_abacus_calc_env(n_cpu=n_cpu, n_gpu=n_gpu, mpi_mode=mpi_mode)
        
        if not abacus_inputs_dir:
            raise FileNotFoundError("必须提供有效的ABACUS计算任务目录")
        abacus_inputs_dir_used = Path(abacus_inputs_dir).absolute()
        if not abacus_inputs_dir_used.exists() or not abacus_inputs_dir_used.is_dir():
            raise FileNotFoundError(f"ABACUS计算任务目录不存在或不可用：{str(abacus_inputs_dir_used)}")
        abacus_log_file = 'abacus.log'
        run_abacus(job_paths=abacus_inputs_dir_used, 
                   log_file=abacus_log_file)

        rel_job_path = os.path.relpath(str(abacus_inputs_dir_used), cwd)
        kwargs['tool_data'] = {
            "job_path": rel_job_path
        }
        rel_abacus_out_dir = os.path.join(rel_job_path, 'OUT.ABACUS')
        
        print("\n### ABACUS 任务运行报告")
        print(f"**工作目录**: {rel_job_path}")
        
        print("\n#### 输出信息\n")
        print(f"- **Log 文件**: {abacus_log_file}")
        print(f"- **输出目录**: {rel_abacus_out_dir}")
        
        print("\n**注意**: 所有的计算输出文件都位于输出目录中。")
        os.chdir(cwd)
        register_path(self, kwargs, 'work_dir', rel_job_path)
        register_path(self, kwargs, 'outputs_dir', rel_abacus_out_dir)
        
    def inputShow(self, **kwargs):
        return f"开始ABACUS计算任务，任务输入参数为{kwargs['args']}。该任务计算需要一定时间，用户可以新开一个对话窗口执行其他任务。"
    
    def outputShow(self, kwargs):
        files = []
        tool_data = kwargs.get('tool_data', {})
        if tool_data.get('job_path') and os.path.exists(tool_data.get('job_path')):
            job_path = tool_data.get('job_path')
            abacus_log_file = str(Path(job_path) / 'abacus.log')
            if os.path.exists(abacus_log_file):
                files.append(abacus_log_file)
            abacus_out_dir = str(Path(job_path) / 'OUT.ABACUS')
            if os.path.exists(abacus_out_dir):
                running_log_files = glob.glob(os.path.join(abacus_out_dir, 'running_*.log'))
                files.extend([p for p in running_log_files if os.path.exists(p)])
        return f"{kwargs['stdout']}", files
    
    def summary(self, kwargs):
        report = "stdout: " + kwargs["stdout"] + "\n" + "stderr: " + kwargs["stderr"] + "\n"
        return f"ABACUS计算任务完成情况：{report}，请你总结任务完成情况，提炼展示关键信息，并与用户进行对话沟通下一步细节！"
    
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
