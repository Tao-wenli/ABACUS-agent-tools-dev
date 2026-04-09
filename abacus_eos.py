from adam_community.tool import Tool
import os
import glob
import json
from pathlib import Path
from typing import Dict, Any, List
from utils.env_setting import setting_abacus_calc_env
from utils.path_registry import register_path

class abacus_worker_eos(Tool, calltype="python"):
    """
    用于执行ABACUS Birch-Murnaghan状态方程(EOS)计算的L2工具，该工具可从准备好的ABACUS计算任务输入出发，开展EOS分析任务。
    
    该工具通过调用ABACUS-agent-tools的EOS计算工具完成计算任务，在该工具内完成如下步骤：
    - 1. 检查ABACUS输入文件有效性并准备计算环境
    - 2. 根据指定参数生成一系列不同晶格参数的结构
    - 3. 对每个结构进行ABACUS自洽场计算
    - 4. 收集各结构的能量-体积数据
    - 5. 使用Birch-Murnaghan方程拟合，获取平衡体积、最小能量、体模量等关键参数
    - 6. 生成拟合曲线图并保存结果
    
    Args:
        abacus_inputs_dir (str) : [PATH_REQUIRED] 必需。 ABACUS计算任务目录，其中至少需要包含ABACUS的输入文件INPUT, STRU, KPT，以及赝势和轨道文件，这些文件通过ABACUS输入文件生成器准备好。
        note (str): 必需。由AI命名的任务备注，用于标识本次执行的具体任务点（例如 "Fe_eos"）。
        stru_scale_number (int): 可选，指定用于EOS计算的结构数量，默认值为3。
        scale_stepsize (float): 可选，指定缩放步长，默认值为0.02，表示原始晶胞大小的2%。
        n_cpu (int, optional): 可选，默认值为6；当设置了n_gpu时，建议设为n_gpu*6。
        n_gpu (Literal[0,1], optional): 可选，GPU卡数，默认值为1；0表示CPU模式。除非用户要求，不开启多卡并行
        mpi_mode (Literal[0, 1], optional): 可选，MPI并行开关，默认值为1。1启用MPI并行，0仅OpenMP并行。
    
    Raises:
        FileNotFoundError: 如果ABACUS计算任务目录不存在，或者目录下没有必要的文件（如INPUT, STRU, KPT等）。
        ValueError: 如果结构不是立方结构（当前仅支持立方结构的EOS计算）。
        RuntimeError: 如果ABACUS计算任务执行失败或返回错误。
    """
    DISPLAY_NAME = "ABACUS状态方程(EOS)计算工具"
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
            from abacusagent.modules.submodules.eos import abacus_eos
        except ImportError as e:
            raise ImportError("Cannot properly import modules from abacus-agent-tools, please check !") from e
        
        cwd = os.getcwd()
        

        # 解析参数
        abacus_inputs_dir = kwargs["args"].get("abacus_inputs_dir")
        stru_scale_number = kwargs["args"].get("stru_scale_number", 3)
        scale_stepsize = kwargs["args"].get("scale_stepsize", 0.02)
        n_cpu = kwargs['args'].get('n_cpu', self.CPU)
        n_gpu = kwargs['args'].get('n_gpu', self.GPU)
        mpi_mode = kwargs['args'].get('mpi_mode', 1)
        
        # 设置计算环境
        setting_abacus_calc_env(n_cpu=n_cpu, n_gpu=n_gpu, mpi_mode=mpi_mode)
        
        if not abacus_inputs_dir:
            raise FileNotFoundError("必须提供有效的ABACUS计算任务目录")
        abacus_inputs_dir_used = Path(abacus_inputs_dir).absolute()
        if not abacus_inputs_dir_used.exists() or not abacus_inputs_dir_used.is_dir():
            raise FileNotFoundError(f"ABACUS计算任务目录不存在或不可用：{str(abacus_inputs_dir_used)}")
        
        eos_results = abacus_eos(
            abacus_inputs_dir = abacus_inputs_dir_used,
            stru_scale_number = stru_scale_number,
            scale_stepsize = scale_stepsize
        )

        if not isinstance(eos_results, dict):
            raise RuntimeError("EOS计算返回结果格式不合法")
        if eos_results.get("message"):
            raise RuntimeError(str(eos_results["message"]))

        eos_work_path = eos_results.get("eos_work_path")
        eos_fig_path = eos_results.get("eos_fig_path")
        E0 = eos_results.get("E0")
        V0 = eos_results.get("V0")
        B0 = eos_results.get("B0")
        B0_deriv = eos_results.get("B0_deriv")

        rel_eos_fig = os.path.relpath(str(eos_fig_path), cwd)
        rel_eos_work_path = os.path.relpath(str(eos_work_path), cwd)
        
        kwargs['tool_data'] = {
            'eos_fig_path': rel_eos_fig,
            'eos_work_path': rel_eos_work_path,
        }

        print("\n### ABACUS 状态方程(EOS)计算报告\n")
        print(f"**工作目录**: {rel_eos_work_path}")
        
        print("\n#### Birch-Murnaghan 拟合结果\n")
        print("| 参数 | 数值 | 单位 |")
        print("| :--- | :--- | :--- |")
        print(f"| 最低能量 (E0) | {E0:.6f} | eV |")
        print(f"| 平衡体积 (V0) | {V0:.6f} | Å³ |")
        print(f"| 体模量 (B0) | {B0:.6f} | GPa |")
        print(f"| B0 导数 (B0') | {B0_deriv:.6f} | - |")
        
        print("\n#### 生成的图表\n")
        if rel_eos_fig:
            print(f"- **EOS 拟合曲线**: {rel_eos_fig}")

        os.chdir(cwd)
        register_path(self, kwargs, 'work_dir', rel_eos_work_path)
    
    def inputShow(self, **kwargs):
        return f"开展ABACUS状态方程(EOS)计算任务，任务输入参数为{kwargs['args']}，该任务计算需要一定时间，用户可以新开一个对话窗口执行其他任务。"
    
    def outputShow(self, kwargs):
        files = []
        tool_data = kwargs.get('tool_data', {})
        if tool_data.get('eos_fig_path') and os.path.exists(tool_data.get('eos_fig_path')):
            files.append(tool_data.get('eos_fig_path'))
        return f"{kwargs['stdout']}", files
    
    def summary(self, kwargs):
        report = "stdout: " + kwargs["stdout"] + "\n" + "stderr: " + kwargs["stderr"] + "\n"
        return f"ABACUS状态方程(EOS)计算任务执行情况：{report}，请你总结任务完成情况，提炼展示关键信息，提醒用户查看EOS拟合曲线图，完成对ABACUS的引用，并询问用户是否还有其他计算任务需求。"
    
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
