from multiprocessing import Value
from adam_community.tool import Tool
import os
import json
from pathlib import Path
from typing import List, Literal
from utils.env_setting import setting_abacus_calc_env
from utils.path_registry import register_path
from utils.atom_selection import load_selected_atoms
import glob

class abacus_worker_charge_diff(Tool, calltype="python"):
    """
    用于执行ABACUS电荷密度差计算的L2工具。该工具可以从准备好的ABACUS计算任务输入出发，开展电荷密度差计算任务。一般来说，用于电子结构可视化的结构是优化后的结构。在计算电荷密度差时，你需要按照用户需求，利用原子索引选取子系统原子。
    
    Args:
        abacus_inputs_dir (str) : [PATH_REQUIRED] 必需。 ABACUS计算任务目录，其中至少需要包含ABACUS的输入文件INPUT, STRU, KPT，以及赝势和轨道文件，这些文件通过ABACUS输入文件生成器准备好。
        note (str): 必需。由AI命名的任务备注，用于标识本次执行的具体任务点（例如 "Fe_charge_diff"）。
        subsys1_atom_index_file (str): [PATH_REQUIRED] 必需。包含子系统1原子索引的JSON文件路径（由 stru_basic_selector 生成）。该文件必须包含 'selected_atoms' 字段，指定第一个子系统的原子索引（从1开始）。第二个子系统的原子索引将由系统中剩余的原子自动确定。
        n_cpu (int, optional): 可选，默认值为6；当设置了n_gpu时，建议设为n_gpu*6。
        n_gpu (Literal[0,1], optional): 可选，GPU卡数，默认值为1；0表示CPU模式。除非用户要求，不开启多卡并行
        mpi_mode (Literal[0, 1], optional): 可选，MPI并行开关，默认值为1。1启用MPI并行，0仅OpenMP并行。
    
    Raises:
        FileNotFoundError: 如果ABACUS计算任务目录不存在，或者目录下没有必要的文件（如INPUT, STRU, KPT等），或者在输出目录中找不到电荷密度差文件。
        ValueError: 如果子系统原子索引为空。
        RuntimeError: 如果ABACUS计算任务执行失败或返回错误。
    """
    DISPLAY_NAME = "ABACUS电荷密度差计算工具"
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
            from abacusagent.modules.submodules.cube import abacus_cal_charge_density_difference
        except ImportError as e:
            raise ImportError("Cannot properly import modules from abacus-agent-tools, please check !") from e
        
        cwd = os.getcwd()
        
        abacus_inputs_dir = kwargs["args"].get("abacus_inputs_dir")
        subsys1_atom_index_file = kwargs["args"].get("subsys1_atom_index_file")
        
        try:
            subsys1_atom_index = load_selected_atoms(subsys1_atom_index_file, required=True)
        except ValueError:
            raise ValueError("必须提供 subsys1_atom_index_file 参数")
        except Exception as e:
            raise RuntimeError(f"Failed to read subsystem 1 atoms from file {subsys1_atom_index_file}: {e}")
                
        n_cpu = kwargs["args"].get("n_cpu", self.CPU)
        n_gpu = kwargs["args"].get("n_gpu", self.GPU)
        mpi_mode = kwargs["args"].get("mpi_mode", 1)
        
        setting_abacus_calc_env(n_cpu=n_cpu, n_gpu=n_gpu, mpi_mode=mpi_mode)
        
        if not abacus_inputs_dir:
            raise FileNotFoundError("必须提供有效的ABACUS计算任务目录")
        abacus_inputs_dir_used = Path(abacus_inputs_dir).absolute()
        if not abacus_inputs_dir_used.exists() or not abacus_inputs_dir_used.is_dir():
            raise FileNotFoundError(f"ABACUS计算任务目录不存在或不可用：{str(abacus_inputs_dir_used)}")
        if not subsys1_atom_index:
            raise ValueError("必须提供子系统1的原子索引")
            
        # Convert 1-based indices (from user/file) to 0-based indices (for internal function)
        subsys1_atom_index_0based = [i - 1 for i in subsys1_atom_index]
        
        cube_results = abacus_cal_charge_density_difference(
            abacus_inputs_dir=abacus_inputs_dir_used, 
            subsys1_atom_index=subsys1_atom_index_0based
        )
        
        if not isinstance(cube_results, dict):
            raise RuntimeError("计算返回结果格式不合法")
        if cube_results.get("message"):
            raise RuntimeError(str(cube_results["message"]))
            
        work_path = cube_results.get("charge_density_diff_work_path")
        file_path = cube_results.get("charge_density_difference_cube_file")
        
        rel_work = os.path.relpath(str(work_path), cwd)
        rel_file = os.path.relpath(str(file_path), cwd)
        
        kwargs["tool_data"] = {
            "charge_diff_work_path": rel_work,
            "charge_diff_file": rel_file,
        }
        
        print("\n### ABACUS 电荷密度差计算报告\n")
        print(f"**工作目录**: {kwargs['tool_data']['charge_diff_work_path']}")
        print(f"**电荷密度差文件**: {kwargs['tool_data']['charge_diff_file']}")
        print(f"**子系统1索引**: {subsys1_atom_index}")
        print("**提示**: 电荷密度可视化可在本平台完成，也可下载后使用 VESTA 等软件进行。")
        
        os.chdir(cwd)
        if work_path:
            register_path(self, kwargs, "work_dir", rel_work)
            
    def inputShow(self, **kwargs):
        return f"开展ABACUS电荷密度差计算任务，任务输入参数为{kwargs['args']}，该任务计算需要一定时间，用户可以新开一个对话窗口执行其他任务。"
        
    def outputShow(self, kwargs):
        files = []
        tool_data = kwargs.get('tool_data', {})
        f = tool_data.get('charge_diff_file')
        if f and os.path.exists(f):
            files.append(f)
        w = tool_data.get('charge_diff_work_path')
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
        return f"ABACUS电荷密度差计算任务执行情况：{report}，请你总结任务完成情况，提炼展示关键信息，提醒用户寻找并下载任务给出的cube格式电荷密度差文件，并与用户进行对话沟通下一步细节。"
        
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
