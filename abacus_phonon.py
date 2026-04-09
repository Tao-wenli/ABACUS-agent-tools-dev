from adam_community.tool import Tool

import os
from pathlib import Path
from typing import Dict, Any, List, Optional
from utils.env_setting import setting_abacus_calc_env
from utils.path_registry import register_path
import glob

class abacus_worker_phonon(Tool, calltype="python"):
    """
    用于执行ABACUS声子色散关系（声子谱）计算的L2工具，该工具可从准备好的ABACUS计算任务输入出发，开展完整的声子分析任务。注意，用于计算声子谱的结构一般是结构优化后的结构。
    
    该工具通过调用ABACUS-agent-tools的声子计算工具完成计算任务，在该工具内完成如下步骤：
    - 1. 检查ABACUS输入文件有效性并准备计算环境
    - 2. 生成超胞结构并创建位移结构
    - 3. 对每个位移结构进行ABACUS自洽场计算以获取力常数
    - 4. 使用Phonopy计算声子谱和态密度
    - 5. 计算热力学性质（熵、自由能、热容）
    - 6. 生成声子色散曲线图（声子谱）和态密度图并保存结果
    
    Args:
        abacus_inputs_dir (str) : [PATH_REQUIRED] 必需。 ABACUS计算任务目录，其中至少需要包含ABACUS的输入文件INPUT, STRU, KPT, 赝势和轨道文件，这些文件通过ABACUS输入文件生成器准备好。
        note (str): 由AI命名的任务备注，用于标识本次执行的具体任务点（例如 "Fe_phonon"）。
        supercell (List[int], optional): 可选，声子计算的超胞矩阵。如果使用默认值None，超胞矩阵将根据晶格向量长度确定，确保所有三个方向的超胞长度大于min_supercell_length。
        displacement_stepsize (float): 可选，有限差分的位移步长，单位为埃，默认值为0.01。
        temperature (float): 可选，计算热学性质的温度，单位为开尔文，默认值为298.15。
        min_supercell_length (float): 可选，如果未提供supercell，生成的超胞将在所有3个方向上具有大于min_supercell_length的晶格向量长度，默认值为10.0埃。
        n_cpu (int, optional): 可选，默认值为6；当设置了n_gpu时，建议设为n_gpu*6。
        n_gpu (Literal[0,1], optional): 可选，GPU卡数，默认值为1；0表示CPU模式。除非用户要求，不开启多卡并行
        mpi_mode (Literal[0, 1], optional): 可选，MPI并行开关，默认值为1。1启用MPI并行，0仅OpenMP并行。
    
    Raises:
        FileNotFoundError: 如果ABACUS计算任务目录不存在，或者目录下没有必要的文件（如INPUT, STRU, KPT等）。
        RuntimeError: 如果ABACUS计算任务执行失败或返回错误。
    """
    DISPLAY_NAME = "ABACUS声子谱计算工具"
    CONDA_ENV = 'abacus-env'
    NETWORK = False
    collection_name = "ABACUS"
    PARTITION = "gpu"
    CPU = 6
    GPU = 1
    MEM_PER_CPU = 4000
    SIF = "abacus:1.0.5"
    SIF = "abacus:1.0.5"
    LEVEL = 2
    
    def call(self, kwargs):
        try:
            from abacusagent.modules.submodules.phonon import abacus_phonon_dispersion
        except ImportError as e:
            raise ImportError("Cannot properly import modules from abacus-agent-tools, please check !") from e
        
        cwd = os.getcwd()
        

        # 解析参数
        abacus_inputs_dir = kwargs["args"].get("abacus_inputs_dir")
        supercell = kwargs["args"].get("supercell", None)
        displacement_stepsize = kwargs["args"].get("displacement_stepsize", 0.01)
        temperature = kwargs["args"].get("temperature", 298.15)
        min_supercell_length = kwargs["args"].get("min_supercell_length", 10.0)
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
        
        phonon_results = abacus_phonon_dispersion(
            abacus_inputs_dir = abacus_inputs_dir_used,
            supercell = supercell,
            displacement_stepsize = displacement_stepsize,
            temperature = temperature,
            min_supercell_length = min_supercell_length
        )

        if not isinstance(phonon_results, dict):
            raise RuntimeError("声子计算返回结果格式不合法")
        if phonon_results.get("message"):
            raise RuntimeError(str(phonon_results["message"]))

        phonon_work_path = phonon_results.get("phonon_work_path")
        band_dos_plot = phonon_results.get("band_dos_plot")
        band_dos_plot = phonon_results.get("band_dos_plot")
        entropy = phonon_results.get("entropy")
        free_energy = phonon_results.get("free_energy")
        heat_capacity = phonon_results.get("heat_capacity")
        max_frequency_THz = phonon_results.get("max_frequency_THz")
        max_frequency_K = phonon_results.get("max_frequency_K")

        rel_phonon_work = os.path.relpath(str(phonon_work_path), cwd) if phonon_work_path else None
        rel_band_dos_plot = os.path.relpath(str(band_dos_plot), cwd) if band_dos_plot else None
        rel_band_dos_plot = os.path.relpath(str(band_dos_plot), cwd) if band_dos_plot else None
        kwargs['tool_data'] = {
            'band_dos_plot': rel_band_dos_plot,
            'band_dos_plot': rel_band_dos_plot,
            'phonon_work_path': rel_phonon_work,
        }

        print("\n### ABACUS 声子计算报告\n")
        print(f"**工作目录**: {rel_phonon_work}")
        if supercell is not None:
            print(f"**超胞矩阵**: {supercell}")

        print(f"\n#### 热力学性质 (T = {temperature} K)\n")
        print("| 性质 | 数值 | 单位 |")
        print("| :--- | :--- | :--- |")
        print(f"| 熵 | {entropy:.6f} | J/(mol·K) |")
        print(f"| 自由能 | {free_energy:.6f} | eV |")
        print(f"| 热容 | {heat_capacity:.6f} | J/(mol·K) |")
        print(f"| 最大频率 (THz) | {max_frequency_THz:.6f} | THz |")
        print(f"| 最大频率 (K) | {max_frequency_K:.6f} | K |")
        
        print("\n#### 生成的图表\n")
        if rel_band_dos_plot:
            print(f"- **声子谱与态密度图**: {rel_band_dos_plot}")

        if phonon_work_path:
            os.chdir(cwd)
            register_path(self, kwargs, 'work_dir', os.path.relpath(str(phonon_work_path), cwd))
    
    def inputShow(self, **kwargs):
        return f"开展ABACUS声子色散关系计算任务，任务输入参数为{kwargs['args']}，该任务计算需要一定时间，用户可以新开一个对话窗口执行其他任务。"
    
    def outputShow(self, kwargs):
        files = []
        tool_data = kwargs.get('tool_data', {})
        if tool_data.get('band_dos_plot') and os.path.exists(tool_data.get('band_dos_plot')):
            files.append(tool_data.get('band_dos_plot'))
        return f"{kwargs['stdout']}", files
    
    def summary(self, kwargs):
        report = "stdout: " + kwargs["stdout"] + "\n" + "stderr: " + kwargs["stderr"] + "\n"
        return f"ABACUS声子色散计算任务执行情况：{report}，请总结任务完成情况，提炼展示关键信息，提醒用户查看声子谱和声子DOS图，完成对ABACUS的引用，并询问用户是否还有其他计算任务需求。"
    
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
