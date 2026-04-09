from adam_community.tool import Tool
import os
from pathlib import Path
from typing import Dict, Any, List
from utils.env_setting import setting_abacus_calc_env
from utils.path_registry import register_path
import os
import glob


class abacus_worker_bader(Tool, calltype="python"):
    """
    用于执行ABACUS Bader电荷计算的L2工具，该工具可从准备好的ABACUS计算任务输入出发，开展完整的Bader电荷分析任务。该工具通过调用ABACUS-agent-tools的Bader电荷计算工具完成计算任务，在该工具内完成如下步骤：
    - 1. 检查ABACUS输入文件有效性并准备计算环境
    - 2. 运行ABACUS计算电荷密度（如已有电荷密度文件则跳过）
    - 3. 处理自旋电荷密度文件（如需合并）
    - 4. 使用Bader分析程序计算每个原子的电荷
    - 5. 收集和整理计算结果
    
    Args:
        abacus_inputs_dir (str) : [PATH_REQUIRED] 必需。 ABACUS计算任务目录，其中至少需要包含ABACUS的输入文件INPUT, STRU, KPT，以及赝势和轨道文件，这些文件通过ABACUS输入文件生成器准备好。
        note (str): 必需。由AI命名的任务备注，用于标识本次执行的具体任务点（例如 "Fe_bader"）。
        n_cpu (int, optional): 可选，默认值为6；当设置了n_gpu时，建议设为n_gpu*6。
        n_gpu (Literal[0, 1], optional): 可选，GPU卡数，默认值为1；0表示CPU模式。除非用户要求，不开启多卡并行
        mpi_mode (Literal[0, 1], optional): 可选，MPI并行开关，默认值为1。1启用MPI并行，0仅OpenMP并行。
    
    Raises:
        FileNotFoundError: 如果ABACUS计算任务目录不存在，或者目录下没有必要的文件（如INPUT, STRU, KPT等）。
        RuntimeError: 如果ABACUS计算任务执行失败或返回错误。
    """
    DISPLAY_NAME = "ABACUS Bader电荷计算工具"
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
            from abacusagent.modules.submodules.bader import abacus_badercharge_run
        except ImportError as e:
            raise ImportError("Cannot properly import modules from abacus-agent-tools, please check !") from e
        
        cwd = os.getcwd()
        
        # 解析参数
        abacus_inputs_dir = kwargs["args"].get("abacus_inputs_dir")
        n_cpu = kwargs['args'].get('n_cpu', self.CPU)
        n_gpu = kwargs['args'].get('n_gpu', self.GPU)
        mpi_mode = kwargs['args'].get('mpi_mode', 1)
        
        setting_abacus_calc_env(n_cpu=n_cpu, n_gpu=n_gpu, mpi_mode=mpi_mode)
        
        if not abacus_inputs_dir:
            raise FileNotFoundError("必须提供有效的ABACUS计算任务目录")
        abacus_inputs_dir_used = Path(abacus_inputs_dir).absolute()
        if not abacus_inputs_dir_used.exists() or not abacus_inputs_dir_used.is_dir():
            raise FileNotFoundError(f"ABACUS计算任务目录不存在或不可用：{str(abacus_inputs_dir_used)}")
        
        abacus_badercharge_results = abacus_badercharge_run(
            abacus_inputs_dir = abacus_inputs_dir_used
        )

        if not isinstance(abacus_badercharge_results, dict):
            raise RuntimeError("Bader电荷计算返回结果格式不合法")
        if abacus_badercharge_results.get("message"):
            raise RuntimeError(f"ABACUS Bader电荷计算任务执行失败！{abacus_badercharge_results['message']}")

        number_of_electrons = abacus_badercharge_results.get("number_of_electrons")
        atom_labels = abacus_badercharge_results.get("atom_labels")
        abacus_workpath = abacus_badercharge_results.get("abacus_workpath")
        badercharge_run_workpath = abacus_badercharge_results.get("badercharge_run_workpath")

        bader_charges_file = Path(badercharge_run_workpath) / "bader_charges.txt"
        with open(bader_charges_file, 'w') as f:
            f.write("原子Bader电荷分析结果：\n")
            if number_of_electrons is None:
                raise RuntimeError("Bader电荷分析结果缺少number_of_electrons字段")
            if atom_labels:
                for i, (atom_label, charge) in enumerate(zip(atom_labels, number_of_electrons)):
                    f.write(f"  原子 {i+1} ({atom_label}): {charge:.6f} e\n")
            else:
                for i, charge in enumerate(number_of_electrons):
                    f.write(f"  原子 {i+1}: {charge:.6f} e\n")

        rel_bader_file = os.path.relpath(str(bader_charges_file), os.getcwd())
        rel_abacus_work = os.path.relpath(str(abacus_workpath), os.getcwd()) if abacus_workpath else None
        rel_bader_run = os.path.relpath(str(badercharge_run_workpath), os.getcwd()) if badercharge_run_workpath else None
        kwargs['tool_data'] = {
            'bader_charges_file': rel_bader_file,
            'abacus_workpath': rel_abacus_work,
            'badercharge_run_workpath': rel_bader_run
        }

        print("\n### ABACUS Bader 电荷分析报告")
        if rel_abacus_work:
            print(f"**ABACUS 工作目录**: {rel_abacus_work}")
        if rel_bader_run:
            print(f"**Bader 工作目录**: {rel_bader_run}")
            
        print("\n#### 分析结果")
        print(f"**Bader 电荷文件**: {rel_bader_file}")
        
        # Display first few lines of the result file if possible
        try:
            with open(bader_charges_file, 'r') as f:
                lines = f.readlines()[:20]
                print("\n**Bader 电荷预览:**")
                print("".join(lines))
                if len(lines) == 20:
                    print("... (更多内容见文件)")
        except Exception:
            pass

        if abacus_workpath:
            register_path(self, kwargs, 'work_dir', abacus_workpath)
        if badercharge_run_workpath:
            register_path(self, kwargs, 'work_dir', badercharge_run_workpath)
        
    def inputShow(self, **kwargs):
        return f"开展ABACUS Bader电荷计算任务，任务输入参数为{kwargs['args']}，该任务计算需要一定时间，用户可以新开一个对话窗口执行其他任务。"
    
    def outputShow(self, kwargs):
        files = []
        tool_data = kwargs.get('tool_data', {})
        if tool_data.get('bader_charges_file') and os.path.exists(tool_data.get('bader_charges_file')):
            files.append(tool_data.get('bader_charges_file'))
        for wkey in ('abacus_workpath', 'badercharge_run_workpath'):
            w = tool_data.get(wkey)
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
        bader_file = kwargs['tool_data'].get("bader_charges_file")
        if bader_file:
            with open(bader_file, 'r') as f:
                bader_content = f.read()
        return f"ABACUS Bader电荷计算任务执行情况：{report}，Bader电荷计算结果：{bader_content}。请你总结任务完成情况，提炼展示关键信息，并与用户进行对话沟通下一步细节"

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


class abacus_basic_bader_from_cube(Tool, calltype="python"):
    """
    基于已有的Cube电荷密度文件直接进行Bader电荷分析的L1工具。

    Args:
        fcube (List[str] | str): [PATH_REQUIRED] 必需。 Cube文件路径或路径列表。
            - 自旋非极化：提供单个Cube文件路径。
            - 自旋极化：提供两个Cube文件路径（spin-up、spin-down）。
        output_json (str, optional): 可选。结果JSON文件保存名，默认'charge_results.json'。
        note (str): 必需。由AI命名的任务备注，用于标识本次执行的具体任务点（例如 "Fe_bader_from_cube"）。

    Raises:
        FileNotFoundError: 当Cube文件不存在时。
        RuntimeError: 当Bader分析失败时。
    """

    DISPLAY_NAME = "Bader电荷分析（基于Cube文件）"
    CONDA_ENV = 'abacus-env'
    NETWORK = False
    PARTITION = "cpu"
    CPU = 6
    GPU = 0
    MEM_PER_CPU = 4000
    SIF = "abacus:1.0.5"
    LEVEL = 1
    
    # to make sure bader in PATH
    setting_abacus_calc_env()

    def call(self, kwargs):
        try:
            from abacusagent.modules.submodules.bader import calculate_bader_charge_from_cube
        except ImportError as e:
            raise ImportError("Cannot properly import modules from abacus-agent-tools, please check !") from e
        try:
            from abacusagent.modules.submodules.bader import calculate_bader_charge_from_cube
        except ImportError as e:
            raise ImportError("Cannot properly import modules from abacus-agent-tools, please check !") from e

        cwd = os.getcwd()
        
        fcube = kwargs['args'].get('fcube')
        output_json = kwargs['args'].get('output_json', 'charge_results.json')

        if isinstance(fcube, list):
            fcube_paths = [Path(p).absolute() for p in fcube]
        else:
            fcube_paths = Path(fcube).absolute()

        try:
            result = calculate_bader_charge_from_cube(fcube_paths)
        except Exception as e:
            raise RuntimeError(f"调用abacus-agent-tools进行Bader电荷分析失败：{e}")
        else:
            if 'charge_results_json' not in result:
                msg = result.get('message', '未知错误')
                raise RuntimeError(f"Bader电荷分析失败：{msg}")

            json_path = Path(result['charge_results_json']).absolute()
            if json_path.name != output_json:
                try:
                    target = json_path.with_name(output_json)
                    json_path.rename(target)
                    json_path = target
                except Exception:
                    pass

            rel_json = os.path.relpath(str(json_path), os.getcwd())
            work_path = result.get('work_path', '')
            rel_work = os.path.relpath(str(work_path), os.getcwd()) if work_path else None
            kwargs['tool_data'] = {
                'charge_results_json': rel_json,
                'work_path': rel_work
            }
            
            print("\n### Bader 电荷分析报告 (基于Cube)")
            if rel_work:
                print(f"**工作目录**: {rel_work}")
            
            print(f"**结果文件**: {os.path.basename(rel_json)}")
            
            # Preview JSON content
            try:
                import json
                with open(json_path, 'r') as f:
                    data = json.load(f)
                    print("\n**结果摘要:**")
                    print(json.dumps(data, indent=2, ensure_ascii=False)[:20] + ("..." if len(json.dumps(data)) > 20 else ""))
            except Exception:
                pass
                
            if work_path:
                register_path(self, kwargs, 'work_dir', rel_work)
                register_path(self, kwargs, 'output_file', rel_json)

    def inputShow(self, **kwargs):
        return f"开始基于Cube文件的Bader电荷分析，任务输入参数为{kwargs['args']}。支持自旋非极化与自旋极化两种模式。"

    def outputShow(self, kwargs):
        files = []
        if 'tool_data' in kwargs and 'charge_results_json' in kwargs['tool_data']:
            files.append(kwargs['tool_data']['charge_results_json'])
        return f"{kwargs['stdout']}", files

    def summary(self, kwargs):
        report = "stdout: " + kwargs["stdout"] + "\n" + "stderr: " + kwargs["stderr"] + "\n"
        return f"基于Cube文件开展的Bader电荷分析（Cube）任务执行情况：{report}，请你总结任务完成情况，提炼展示关键信息，并与用户进行对话沟通下一步细节"
