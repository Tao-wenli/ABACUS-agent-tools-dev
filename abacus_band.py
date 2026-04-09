from adam_community.tool import Tool
import os
import glob
from pathlib import Path
from typing import Dict, Any, List, Literal
from utils.env_setting import setting_abacus_calc_env
from utils.path_registry import register_path

class abacus_worker_band(Tool, calltype="python"):
    """
    用于执行ABACUS能带计算的L2工具，该工具可从准备好的ABACUS计算任务输入出发，在输入文件目录下开展完整的ABACUS能带计算任务。注意，用于计算能带的结构一般是结构优化后的结构。能带计算完成之后，将给出能带计算任务的路径，pdf格式的能带图，能隙(band gap)大小等结果。注：如果用户要计算HOMO-LUMO gap，请你开展能带计算，并提醒用户周期性体系不存在HOMO-LUMO Gap概念，只有band gap概念。
    
    Args:
        abacus_inputs_dir (str) :  [PATH_REQUIRED] 必需。 ABACUS计算任务目录，其中至少需要包含ABACUS的输入文件INPUT, STRU, KPT，以及赝势和轨道文件，这些文件通过ABACUS输入文件生成器准备好。
        note (str): 必需。由AI命名的任务备注，用于标识本次执行的具体任务点（例如 "Fe_band"）。
        energy_min (float, optional) : 可选。能带计算和作图的能量范围最小值，单位为eV。默认值为-10.0。
        energy_max (float, optional) : 可选。能带计算和作图的能量范围最大值，单位为eV。默认值为10.0。
        mode (Literal["pyatb", "nscf", "auto"], optional) : 可选。能带计算模式，可选值为"pyatb", "nscf", "auto"。
            - "pyatb"表示使用PyATB计算能带；
            - "nscf"表示使用ABACUS自洽后的非自洽(NSCF)计算能带；
            - "auto"表示根据INPUT文件中的basis_type和abacus_inputs_dir中的文件自动决定使用"nscf"还是"pyatb"模式。
              -- 如果abacus_inputs_dir中有电荷文件，将使用"nscf"模式。
              -- 如果abacus_inputs_dir中有矩阵文件，将使用"pyatb"模式。
              -- 如果abacus_inputs_dir中既没有矩阵文件也没有电荷文件，将根据basis_type决定。如果basis_type为lcao，将使用"pyatb"模式；如果basis_type为pw，将使用"nscf"模式。
            默认值为"auto"。注意，当基组为PW时，只能使用ABACUS自带的非自洽(NSCF)计算能带。
        kpath (List[str] | List[List[str]], optional): 可选。能带路径的高对称点标签序列，默认值为None, 此时将自动生成。该值必须与 high_symm_points 同时提供且均非空。
            - 连续路径：例如 ['G', 'M', 'K', 'G']
            - 不连续路径：例如 [['G', 'X', 'P', 'N', 'M', 'S'], ['S_0', 'G', 'R']]
            - 标签必须能在 high_symm_points 中找到坐标
            - 传入空列表 [] 或包含未知标签会导致路径构造失败，请勿传入空列表。如不自定义，请保持该参数为 None。
        high_symm_points (Dict[str, List[float]], optional): 可选。高对称点的倒空间分数坐标字典，默认值为None，此时将自动生成。必须与 kpath 同时提供且非空。
            - 键必须覆盖 kpath 中的所有标签:值以三元数组 [kx, ky, kz] 给出。例如{'G': [0, 0, 0], 'M': [0.5, 0.0, 0.0], 'K': [0.33333333, 0.33333333, 0.0], 'G': [0, 0, 0]}
            - 缺失或为空可能导致路径构造失败或后续计算异常。如不自定义，请保持该参数为 None。
        insert_point_nums (int, optional): 可选。相邻高对称点之间的插值点数量，默认值为 30。
            - 仅当显式提供了有效的 kpath 与 high_symm_points 时生效；每段尾点固定为 1；不连续路径的每段均使用该插值数。
        n_cpu (int, optional): 可选，默认值为6；当设置了n_gpu时，建议设为n_gpu*6。
        n_gpu (Literal[0,1], optional): 可选，GPU卡数，默认值为1；0表示CPU模式。除非用户要求，不开启多卡并行
        mpi_mode (Literal[0, 1], optional) : 可选，MPI并行开关，默认值为1。1启用MPI并行，0仅OpenMP并行。
        
    Raises:
        ValueError: 当无法根据结构自动生成K点路径时抛出
        RuntimeError: 当调用abacus-agent-tools开展ABACUS能带计算任务执行时出错
    """
    DISPLAY_NAME = "ABACUS能带性质计算工具"
    CONDA_ENV = 'abacus-env'
    NETWORK = False
    collection_name = "ABACUS"
    PARTITION = "gpu"
    CPU = 6
    GPU = 1
    SIF = "abacus:1.0.5"
    MEM_PER_CPU = 4000
    LEVEL = 2
    
    def call(self, kwargs):
        try:
            from abacusagent.modules.submodules.band import abacus_cal_band
        except ImportError as e:
            raise ImportError("Cannot properly import modules from abacus-agent-tools, please check !") from e
                
        cwd = os.getcwd()
        

        abacus_inputs_dir = kwargs["args"].get("abacus_inputs_dir")
        energy_min = kwargs["args"].get("energy_min", -10.0)
        energy_max = kwargs["args"].get("energy_max", 10.0)
        mode = kwargs["args"].get("mode", "auto")
        kpath = kwargs["args"].get("kpath", None)
        high_symm_points = kwargs["args"].get("high_symm_points", None)
        insert_point_nums = kwargs["args"].get("insert_point_nums", 30)
        n_cpu = kwargs['args'].get('n_cpu', self.CPU)
        n_gpu = kwargs['args'].get('n_gpu', self.GPU)
        mpi_mode = kwargs['args'].get('mpi_mode', 1)
        
        setting_abacus_calc_env(n_cpu=n_cpu, n_gpu=n_gpu, mpi_mode=mpi_mode)

        if not abacus_inputs_dir:
            raise FileNotFoundError("必须提供有效的ABACUS计算任务目录")
        abacus_inputs_dir_used = Path(abacus_inputs_dir).absolute()
        if not abacus_inputs_dir_used.exists() or not abacus_inputs_dir_used.is_dir():
            raise FileNotFoundError(f"ABACUS计算任务目录不存在或不可用：{str(abacus_inputs_dir_used)}")
        
        if not kpath:
            kpath = None
        if not high_symm_points:
            high_symm_points = None
        # kpath None: use seekpath to generate kline in abacus-agent-tools

        abacus_cal_band_results = abacus_cal_band(
            abacus_inputs_dir = abacus_inputs_dir_used,
            mode = mode,
            kpath = kpath,
            high_symm_points = high_symm_points,
            energy_min = energy_min,
            energy_max = energy_max,
            insert_point_nums = insert_point_nums)

        if not isinstance(abacus_cal_band_results, dict):
            raise RuntimeError("能带计算返回结果格式不合法")

        message = abacus_cal_band_results.get("message")
        band_calc_dir = abacus_cal_band_results.get("band_calc_dir")
        band_gap = abacus_cal_band_results.get("band_gap")
        band_picture_path = abacus_cal_band_results.get("band_picture")

        if message and not band_calc_dir:
            raise RuntimeError(f"能带计算任务执行失败：{message}")

        # 正常情况 message 为计算说明；异常情况已在上方抛出

        rel_band_calc_dir = os.path.relpath(str(band_calc_dir), cwd) if band_calc_dir else None
        rel_band_picture = os.path.relpath(str(band_picture_path), cwd) if band_picture_path else None
        
        print("\n### ABACUS 能带计算报告")
        if rel_band_calc_dir:
            print(f"**工作目录**: {rel_band_calc_dir}")
        
        print("\n#### 计算结果\n")
        print("| 指标 | 数值 |")
        print("| :--- | :--- |")
        print(f"| 能隙 | {band_gap} eV |")
        print(f"| 计算方法 | {message} |")
        if rel_band_picture:
            print(f"| 能带图 | {os.path.basename(rel_band_picture)} |")
        
        print(f"\n**注**: 能带结构图可在文件列表中查看。")
        kwargs['tool_data'] = {
            'band_picture': rel_band_picture,
            'band_calc_dir': rel_band_calc_dir,
        }
        if band_calc_dir:
            os.chdir(cwd)
            register_path(self, kwargs, 'work_dir', rel_band_calc_dir)
        
    def inputShow(self, **kwargs):
        return f"开始进行基于ABACUS的能带计算任务，任务输入参数为{kwargs['args']}。该任务计算需要一定时间，用户可以新开一个对话窗口执行其他任务。在LCAO基组下，本任务将采用更为高效的PyATB软件结合ABACUS进行。任务支持自定义能带路径K点文件或者自定义高对称点坐标，未提供时将自动生成建议路径。"
    
    def outputShow(self, kwargs):
        files = []
        tool_data = kwargs.get('tool_data', {})
        if tool_data.get('band_picture') and os.path.exists(tool_data.get('band_picture')):
            files.append(tool_data.get('band_picture'))
        if tool_data.get('band_calc_dir') and os.path.exists(tool_data.get('band_calc_dir')):
            band_calc_dir = tool_data.get('band_calc_dir')
            abacus_log_file = str(Path(band_calc_dir) / 'abacus.log')
            if os.path.exists(abacus_log_file):
                files.append(abacus_log_file)
            abacus_out_dir = str(Path(band_calc_dir) / 'OUT.ABACUS')
            if os.path.exists(abacus_out_dir):
                running_log_files = glob.glob(os.path.join(abacus_out_dir, 'running_*.log'))
                files.extend([p for p in running_log_files if os.path.exists(p)])
        return f"{kwargs['stdout']}", files
    
    def summary(self, kwargs):
        report = "stdout: " + kwargs["stdout"] + "\n" + "stderr: " + kwargs["stderr"] + "\n"
        return f"ABACUS能带计算任务执行情况：{report}, 请你总结任务完成情况，提炼展示关键信息，并与用户进行对话沟通下一步细节"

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
