
from adam_community.tool import Tool
import os
import json
import io
from contextlib import redirect_stdout
from pathlib import Path
from typing import Dict, Any, List, Optional, Literal
from utils.env_setting import setting_abacus_calc_env
from utils.path_registry import register_path
from utils.atom_selection import load_selected_atoms

class abacus_worker_vibration(Tool, calltype="python"):
    """
    用于执行ABACUS振动分析的 L2 工具。该工具可从准备好的ABACUS计算任务输入出发，开展振动分析任务。注意，用于开展振动分析的结构一般是结构优化后的结构。
    
    Args:
        abacus_inputs_dir (str) : [PATH_REQUIRED] 必需。 ABACUS计算任务目录，其中至少需要包含ABACUS的输入文件INPUT, STRU, KPT, 赝势和轨道文件，这些文件通过ABACUS输入文件生成器准备好。
        note (str): 必需。由AI命名的任务备注，用于标识本次执行的具体任务点（例如 "H2O_vibration"）。
        selected_atoms_file (str): [PATH_REQUIRED] 必需。包含原子索引的JSON文件路径（由 stru_basic_selector 生成）。对于表面吸附系统，建议仅包含吸附原子。对于分子振动分析，建议包含所有原子。
        stepsize (float, optional): 可选，振动分析期间原子笛卡尔坐标的位移步长，单位为埃，默认值为0.01埃，通常足够准确。
        temperature (float, optional): 可选，用于计算热力学量的温度，单位为开尔文，默认值为298.15 K。
        n_cpu (int, optional): 可选，默认值为6；当设置了n_gpu时，建议设为n_gpu*6。
        n_gpu (Literal[0,1], optional): 可选，GPU卡数，默认值为1；0表示CPU模式。除非用户要求，不开启多卡并行
        mpi_mode (Literal[0, 1], optional): 可选，MPI并行开关，默认值为1。1启用MPI并行，0仅OpenMP并行。
    
    Raises:
        FileNotFoundError: 如果ABACUS计算任务目录不存在，或者目录下没有必要的文件（如INPUT, STRU, KPT等）。
        RuntimeError: 如果ABACUS计算任务执行失败或返回错误。
    """
    DISPLAY_NAME = "ABACUS振动分析工具"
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
            from abacusagent.modules.submodules.vibration import abacus_vibration_analysis
        except ImportError as e:
            raise ImportError("Cannot properly import modules from abacus-agent-tools, please check !") from e
        
        cwd = os.getcwd()
        
        # 解析参数
        abacus_inputs_dir = kwargs["args"].get("abacus_inputs_dir")
        selected_atoms_file = kwargs["args"].get("selected_atoms_file")
        
        try:
            selected_atoms = load_selected_atoms(selected_atoms_file, required=True)
        except ValueError:
            raise ValueError("必须提供 selected_atoms_file 参数")
        except Exception as e:
             raise RuntimeError(f"Failed to read selected atoms from file {selected_atoms_file}: {e}")

        stepsize = kwargs["args"].get("stepsize", 0.01)
        temperature = kwargs["args"].get("temperature", 298.15)
        n_cpu = kwargs['args'].get('n_cpu', self.CPU)
        n_gpu = kwargs['args'].get('n_gpu', self.GPU)
        mpi_mode = kwargs['args'].get('mpi_mode', 1)
        
        
        if not selected_atoms:
            print("Warning：未提供振动分析中的原子索引，将默认包含所有原子")
            selected_atoms = None
        
        # 设置计算环境
        setting_abacus_calc_env(n_cpu=n_cpu, n_gpu=n_gpu, mpi_mode=mpi_mode)
        
        if not abacus_inputs_dir:
            raise FileNotFoundError("必须提供有效的ABACUS计算任务目录")
        abacus_inputs_dir_used = Path(abacus_inputs_dir).absolute()
        if not abacus_inputs_dir_used.exists() or not abacus_inputs_dir_used.is_dir():
            raise FileNotFoundError(f"ABACUS计算任务目录不存在或不可用：{str(abacus_inputs_dir_used)}")
        
        with redirect_stdout(io.StringIO()):
            vibration_results = abacus_vibration_analysis(
                abacus_inputs_dir = abacus_inputs_dir_used,
                selected_atoms = selected_atoms,
                stepsize = stepsize,
                temperature = temperature
            )

        if not isinstance(vibration_results, dict):
            raise RuntimeError("振动分析返回结果格式不合法")
        if vibration_results.get("message"):
            raise RuntimeError(str(vibration_results["message"]))

        frequencies = vibration_results.get("frequencies")
        zero_point_energy = vibration_results.get("zero_point_energy")
        
        # Extract thermodynamic properties from nested dictionary
        thermo_corr = vibration_results.get("thermo_corr", {}).get(temperature, {})
        vib_entropy = thermo_corr.get("entropy")
        vib_free_energy = thermo_corr.get("free_energy")
        
        vib_analysis_work_dir = vibration_results.get("vib_analysis_work_path")

        rel_work_dir = os.path.relpath(str(vib_analysis_work_dir), cwd) if vib_analysis_work_dir else None
        kwargs['tool_data'] = {
            'vib_analysis_work_dir': rel_work_dir
        }

        print(f"\n### ABACUS振动分析结果\n")
        print(f"- **工作路径**: {rel_work_dir}")
        imag_freqs = [f for f in (frequencies or []) if f < 0]
        real_freqs = [f for f in (frequencies or []) if f > 0]
        print(f"\n#### 振动频率统计\n")
        print(f"- **虚频数量**: {len(imag_freqs)}")
        print(f"- **实频数量**: {len(real_freqs)}")
        print(f"- **总振动模式数**: {len(frequencies or [])}")
        if imag_freqs:
            print(f"- **虚频列表 (cm⁻¹)**: {', '.join([f'{abs(f):.2f}i' for f in sorted(imag_freqs, key=abs)])}")
        print(f"\n#### 热力学性质 (T = {temperature} K)\n")
        # 如果有虚频，相关热力学量是无意义的，可能没有输出。
        if zero_point_energy is not None:
            print(f"- **零点能**: {zero_point_energy:.6f} eV")
        else:
            print(f"- **零点能**: N/A")
            
        if vib_entropy is not None:
            print(f"- **振动熵**: {vib_entropy:.6f} eV/K")
        else:
            print(f"- **振动熵**: N/A")
            
        if vib_free_energy is not None:
            print(f"- **振动亥姆霍兹自由能**: {vib_free_energy:.6f} eV")
        else:
            print(f"- **振动亥姆霍兹自由能**: N/A")
        if selected_atoms is not None:
            print(f"- **参与振动分析的原子索引**: {selected_atoms}")
        
        if frequencies:
            print("\n#### 详细频率列表\n")
            print("| Mode | Frequency (cm⁻¹) | Character |")
            print("| :---: | :---: | :---: |")
            for i, f in enumerate(frequencies):
                char = "Imaginary" if f < 0 else "Real"
                val = f"{abs(f):.2f}i" if f < 0 else f"{f:.2f}"
                print(f"| {i} | {val} | {char} |")
        if vib_analysis_work_dir:
            os.chdir(cwd)
            register_path(self, kwargs, 'work_dir', rel_work_dir)
    
    def inputShow(self, **kwargs):
        return f"开展ABACUS振动分析任务，任务输入参数为{kwargs['args']}，该任务计算需要一定时间，用户可以新开一个对话窗口执行其他任务。"
    
    def outputShow(self, kwargs):
        files = []
        # ASE traj文件暂不支持可视化，所以振动分析暂时没有可以展示的东西
        return f"{kwargs['stdout']}", files
    
    def summary(self, kwargs):
        report = "stdout: " + kwargs["stdout"] + "\n" + "stderr: " + kwargs["stderr"] + "\n"
        return f"ABACUS振动分析任务执行情况：{report}，请你总结任务完成情况，提炼展示关键信息，提醒用户检查振动分析结果，并询问用户是否还有其他计算任务需求。"
    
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
