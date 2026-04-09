from adam_community.tool import Tool
import os
import glob
import json
from pathlib import Path
from typing import Dict, Any, Literal
from utils.env_setting import setting_abacus_calc_env
from utils.path_registry import register_path

class abacus_worker_work_function(Tool, calltype="python"):
    """
    用于执行ABACUS功函数(Work Function)计算的L2工具，该工具可从准备好的ABACUS计算任务输入出发，开展功函数计算任务。
    
    该工具通过调用ABACUS-agent-tools的功函数计算工具完成计算任务，在该工具内完成如下步骤：
    - 1. 检查ABACUS输入文件有效性并准备计算环境
    - 2. 设置计算类型为自洽场(SCF)计算并输出静电势
    - 3. 运行ABACUS计算获取静电势cube文件
    - 4. 对静电势进行一维平均处理
    - 5. 计算功函数值（真空能级与费米能级的差值）
    - 6. 生成静电势分布图并保存结果
    
    Args:
        abacus_inputs_dir (str): [PATH_REQUIRED] 必需。 ABACUS计算任务目录，其中至少需要包含ABACUS的输入文件INPUT, STRU, KPT，以及赝势和轨道文件，这些文件通过ABACUS输入文件生成器准备好。
        note (str): 必需。由AI命名的任务备注，用于标识本次执行的具体任务点（例如 "Fe_work_function"）。
        vacuum_direction (Literal[0, 1, 2], optional): 可选，用于计算功函数的真空层方向，可选值为0, 1, 2，分别对应'x', 'y', 'z'；默认值为1 (对应"y")。请你在填写此参数前确认结构的真空层实际位置，确保指定方向与实际真空层位置一致。
        n_cpu (int, optional): 可选，默认值为6；当设置了n_gpu时，建议设为n_gpu*6。
        n_gpu (Literal[0,1], optional): 可选，GPU卡数，默认值为1；0表示CPU模式。除非用户要求，不开启多卡并行
        mpi_mode (Literal[0, 1], optional): 可选，MPI并行开关，默认值为1。1启用MPI并行，0仅OpenMP并行。
    
    Raises:
        FileNotFoundError: 如果ABACUS计算任务目录不存在，或者目录下没有必要的文件（如INPUT, STRU, KPT等）。
        RuntimeError: 如果ABACUS计算任务执行失败或返回错误。
        ValueError: 如果输入参数不符合要求，如不支持的自旋极化类型等。
    """
    DISPLAY_NAME = "ABACUS功函数计算工具"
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
            from abacusagent.modules.submodules.work_function import abacus_cal_work_function
        except ImportError as e:
            raise ImportError("Cannot properly import modules from abacus-agent-tools, please check !") from e
        
        cwd = os.getcwd()
        
        # 解析参数
        abacus_inputs_dir = kwargs["args"].get("abacus_inputs_dir")
        vacuum_direction = kwargs["args"].get("vacuum_direction", 1)
        n_cpu = kwargs['args'].get('n_cpu', self.CPU)
        n_gpu = kwargs['args'].get('n_gpu', self.GPU)
        mpi_mode = kwargs['args'].get('mpi_mode', 1)
        
        # 参数验证
        if vacuum_direction not in (0, 1, 2):
            raise ValueError(f"vacuum_direction必须为0/1/2之一，且分别对应x/y/z，当前值为: {vacuum_direction}")
        _axis_map = {0: 'x', 1: 'y', 2: 'z'}
        _vacuum_char = _axis_map[vacuum_direction]
        
        # 设置计算环境
        setting_abacus_calc_env(n_cpu=n_cpu, n_gpu=n_gpu, mpi_mode=mpi_mode)
        
        if not abacus_inputs_dir:
            raise FileNotFoundError("必须提供有效的ABACUS计算任务目录")
        abacus_inputs_dir_used = Path(abacus_inputs_dir).absolute()
        if not abacus_inputs_dir_used.exists() or not abacus_inputs_dir_used.is_dir():
            raise FileNotFoundError(f"ABACUS计算任务目录不存在或不可用：{str(abacus_inputs_dir_used)}")
        
        work_function_results = abacus_cal_work_function(
            abacus_inputs_dir=abacus_inputs_dir_used,
            vacuum_direction=_vacuum_char
        )

        if not isinstance(work_function_results, dict):
            raise RuntimeError("功函数计算返回结果格式不合法")
        if work_function_results.get("message"):
            raise RuntimeError(str(work_function_results["message"]))

        work_path = work_function_results.get("elecstat_pot_work_function_work_path")
        elecstat_pot_file = work_function_results.get("elecstat_pot_file")
        averaged_elecstat_pot_plot = work_function_results.get("averaged_elecstat_pot_plot")
        wf_results = work_function_results.get("work_function_results")
        work_function = None
        if isinstance(wf_results, list) and len(wf_results) > 0 and isinstance(wf_results[0], dict):
            work_function = wf_results[0].get("work_function")

        rel_work_path = os.path.relpath(str(work_path), cwd)
        rel_elecstat = os.path.relpath(str(elecstat_pot_file), cwd) if elecstat_pot_file else None
        rel_plot = os.path.relpath(str(averaged_elecstat_pot_plot), cwd) if averaged_elecstat_pot_plot else None
        
        print("\n### ABACUS 功函数计算报告")
        if rel_work_path:
            print(f"**工作目录**: {rel_work_path}")
            
        print("\n#### 计算结果\n")
        print("| 指标 | 数值 |")
        print("| :--- | :--- |")
        
        wf_value = None
        if isinstance(work_function, (int, float)):
            wf_value = float(work_function)
        else:
            try:
                if work_function is not None:
                    wf_value = float(work_function)
            except (TypeError, ValueError):
                wf_value = None
                
        if wf_value is not None:
            print(f"| 功函数 | **{wf_value:.6f} eV** |")
        else:
            print("| 功函数 | N/A |")
            
        print(f"| 真空层方向 | {vacuum_direction} ({_vacuum_char}) |")
        
        print("\n#### 生成文件")
        if rel_elecstat:
            print(f"- **静电势文件**: {rel_elecstat}")
        if rel_plot:
            print(f"- **静电势分布图**: {rel_plot}")
            
        print("\n**注意**: 请查看文件列表以获取生成的分布图。")
        
        if rel_work_path:
            os.chdir(cwd)
            register_path(self, kwargs, 'work_dir', rel_work_path)

        tool_data = {}
        if rel_work_path:
            tool_data["work_path"] = rel_work_path
        if rel_elecstat:
            tool_data["elecstat_pot_file"] = rel_elecstat
        if rel_plot:
            tool_data["averaged_elecstat_pot_plot"] = rel_plot
        kwargs['tool_data'] = tool_data
    
    def inputShow(self, **kwargs):
        return f"开展ABACUS功函数计算任务，任务输入参数为{kwargs['args']}，该任务计算需要一定时间，用户可以新开一个对话窗口执行其他任务。"
    
    def outputShow(self, kwargs):
        files = []
        tool_data = kwargs.get('tool_data', {})
        if tool_data.get('work_path') and os.path.exists(tool_data.get('work_path')):
            work_path = tool_data.get('work_path')
            abacus_log_file = os.path.join(work_path, 'abacus.log')
            if os.path.exists(abacus_log_file):
                files.append(abacus_log_file)
            abacus_out_dir = os.path.join(work_path, 'OUT.ABACUS')
            if os.path.exists(abacus_out_dir):
                running_log_files = glob.glob(os.path.join(abacus_out_dir, 'running_*.log'))
                files.extend([p for p in running_log_files if os.path.exists(p)])
        
        if tool_data.get('elecstat_pot_file') and os.path.exists(tool_data.get('elecstat_pot_file')):
            files.append(tool_data.get('elecstat_pot_file'))
        
        if tool_data.get('averaged_elecstat_pot_plot') and os.path.exists(tool_data.get('averaged_elecstat_pot_plot')):
            files.append(tool_data.get('averaged_elecstat_pot_plot'))
            
        return f"{kwargs['stdout']}", files
    
    def summary(self, kwargs):
        report = "stdout: " + kwargs["stdout"] + "\n" + "stderr: " + kwargs["stderr"] + "\n"
        return f"ABACUS功函数计算任务完成情况：{report}，请你总结任务完成情况，提炼展示关键信息，提醒用户查看功函数计算结果，并询问用户是否还有其他计算任务需求。"
    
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
