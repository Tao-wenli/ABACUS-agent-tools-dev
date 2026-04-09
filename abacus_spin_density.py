from adam_community.tool import Tool
import os
from pathlib import Path
from typing import Literal
from utils.env_setting import setting_abacus_calc_env
from utils.path_registry import register_path
import glob

class abacus_worker_spin_density(Tool, calltype="python"):
    """
    用于执行ABACUS自旋密度计算的L2工具。该工具可以从准备好的ABACUS计算任务输入出发，开展自旋密度计算任务。一般来说，用于电子结构可视化的结构是优化后的结构。
    
    Args:
        abacus_inputs_dir (str) : [PATH_REQUIRED] 必需。 ABACUS计算任务目录，其中至少需要包含ABACUS的输入文件INPUT, STRU, KPT，以及赝势和轨道文件，这些文件通过ABACUS输入文件生成器准备好。
        note (str): 必需。由AI命名的任务备注，用于标识本次执行的具体任务点（例如 "Fe_spin_density"）。
        n_cpu (int, optional): 可选，默认值为6；当设置了n_gpu时，建议设为n_gpu*6。
        n_gpu (Literal[0,1], optional): 可选，GPU卡数，默认值为1；0表示CPU模式。除非用户要求，不开启多卡并行
        mpi_mode (Literal[0, 1], optional): 可选，MPI并行开关，默认值为1。1启用MPI并行，0仅OpenMP并行。
    
    Raises:
        FileNotFoundError: 如果ABACUS计算任务目录不存在，或者目录下没有必要的文件（如INPUT, STRU, KPT等）。
        RuntimeError: 如果ABACUS计算任务执行失败或返回错误，或者自旋密度计算时nspin不是2。
    """
    DISPLAY_NAME = "ABACUS自旋密度计算工具"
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
            from abacusagent.modules.submodules.cube import abacus_cal_spin_density
        except ImportError as e:
            raise ImportError("Cannot properly import modules from abacus-agent-tools, please check !") from e
        
        cwd = os.getcwd()
        
        abacus_inputs_dir = kwargs["args"].get("abacus_inputs_dir")
        n_cpu = kwargs["args"].get("n_cpu", self.CPU)
        n_gpu = kwargs["args"].get("n_gpu", self.GPU)
        mpi_mode = kwargs["args"].get("mpi_mode", 1)
        
        setting_abacus_calc_env(n_cpu=n_cpu, n_gpu=n_gpu, mpi_mode=mpi_mode)
        
        if not abacus_inputs_dir:
            raise FileNotFoundError("必须提供有效的ABACUS计算任务目录")
        abacus_inputs_dir_used = Path(abacus_inputs_dir).absolute()
        if not abacus_inputs_dir_used.exists() or not abacus_inputs_dir_used.is_dir():
            raise FileNotFoundError(f"ABACUS计算任务目录不存在或不可用：{str(abacus_inputs_dir_used)}")
            
        cube_results = abacus_cal_spin_density(abacus_inputs_dir=abacus_inputs_dir_used)
        
        if not isinstance(cube_results, dict):
            raise RuntimeError("计算返回结果格式不合法")
        if cube_results.get("message"):
            raise RuntimeError(str(cube_results["message"]))
            
        work_path = cube_results.get("spin_density_work_path")
        file_path = cube_results.get("spin_density_file")
        
        rel_work = os.path.relpath(str(work_path), cwd)
        rel_file = os.path.relpath(str(file_path), cwd)
        
        kwargs["tool_data"] = {
            "spin_density_work_path": rel_work,
            "spin_density_file": rel_file,
            }
        
        print("\n### ABACUS 自旋密度报告\n")
        print(f"**工作目录**: {kwargs['tool_data']['spin_density_work_path']}")
        print(f"**自旋密度文件**: {kwargs['tool_data']['spin_density_file']}")
        print("**提示**: 电荷密度可视化可在本平台完成，也可下载后使用 VESTA 等软件进行。")
        
        os.chdir(cwd)
        if work_path:
            register_path(self, kwargs, "work_dir", rel_work)
            
    def inputShow(self, **kwargs):
        return f"开展ABACUS自旋密度计算任务，任务输入参数为{kwargs['args']}，该任务计算需要一定时间，用户可以新开一个对话窗口执行其他任务。"
        
    def outputShow(self, kwargs):
        files = []
        tool_data = kwargs.get('tool_data', {})
        f = tool_data.get('spin_density_file')
        if f and os.path.exists(f):
            files.append(f)
        w = tool_data.get('spin_density_work_path')
        if w and os.path.exists(w):
            abacus_log_file = os.path.join(w, 'abacus.log')
            if os.path.exists(abacus_log_file):
                files.append(abacus_log_file)
            abacus_out_dir = os.path.join(w, 'OUT.ABACUS')
            if os.path.exists(abacus_out_dir):
                running_log_files = glob.glob(os.path.join(abacus_out_dir, 'running_*.log'))
                files.extend([p for p in running_log_files if os.path.exists(p)])
        return f"{kwargs['stdout']}", files
        
    def summary(self, kwargs):
        report = "stdout: " + kwargs["stdout"] + "\n" + "stderr: " + kwargs["stderr"] + "\n"
        return f"ABACUS自旋密度计算任务执行情况：{report}，请你总结任务完成情况，提炼展示关键信息，提醒用户寻找并下载任务给出的cube格式自旋密度文件，并与用户进行对话沟通下一步细节。"
        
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
