from adam_community.tool import Tool
import os
import glob
from pathlib import Path
from typing import Dict, Any, List, Literal, Union, Tuple
from utils.env_setting import setting_abacus_calc_env
from utils.path_registry import register_path
from utils.plot_post import plot_md_results

class abacus_worker_md(Tool, calltype="python"):
    """
    用于执行ABACUS分子动力学(Molecular Dynamics, MD)计算的L2工具，该工具可从准备好的ABACUS计算任务输入出发，开展完整的 ABACUS 第一性原理分子动力学 (AIMD) 计算任务。
    
    该工具通过调用ABACUS-agent-tools的MD计算工具完成MD计算任务，在该工具内完成如下步骤：
    - 1. 检查ABACUS输入文件有效性并准备计算环境
    - 2. 根据用户指定的参数设置分子动力学计算条件
    - 3. 执行ABACUS分子动力学计算
    - 4. 收集计算结果并将MD轨迹转换为ASE Trajectory格式
    
    Args:
        abacus_inputs_dir (str) : [PATH_REQUIRED] 必需。 ABACUS计算任务目录，其中至少需要包含ABACUS的输入文件INPUT, STRU, KPT，以及赝势和轨道文件，这些文件通过ABACUS输入文件生成器准备好。
        note (str): 必需。由AI命名的任务备注，用于标识本次执行的具体任务点（例如 "Fe_md"）。
        md_type (Literal['nve', 'nvt', 'npt', 'langevin']) : 可选。分子动力学模拟所使用的运动方程积分算法。
            - nve: NVE系综（微正则系综），使用速度Verlet算法。
            - nvt: NVT系综（正则系综），保持粒子数、体积和温度恒定。
            - npt: 基于Nose-Hoover风格的NPT系综（等温等压系综），保持粒子数、压力和温度恒定。
            - langevin: 带有Langevin热浴的NVT系综。
            默认值为'nve'。
        md_nstep (int) : 可选。分子动力学模拟的总步数，默认为10。
        md_dt (float) : 可选。分子动力学模拟的时间步长，单位为飞秒(fs)，默认为1.0。
        md_tfirst (float) : 可选。初始温度，单位为开尔文(K)，默认为300.0。
            - 若设置大于0，则根据该值生成初始速度。
            - 若设置小于或等于0，则尝试从STRU文件中读取初始速度。
        md_tlast (float) : 可选。最终温度，单位为开尔文(K)，仅用于NVT/NPT模拟，默认为300.0。
            - 若设置小于0，则md_tlast会被设置为md_tfirst的值。
            - 若设置与md_tfirst不同，则ABACUS会自动将温度从md_tfirst变化到md_tlast。
        md_thermostat (Literal['nhc', 'anderson', 'berendsen', 'rescaling', 'rescale_v']) : 可选。NVT系综中使用的温度控制方法，默认为'nhc'。
            - nhc: Nose-Hoover链热浴，具体细节参见md_tfreq和md_tchain参数。
            - anderson: Anderson热浴，具体细节参见md_nraise参数。
            - berendsen: Berendsen热浴，具体细节参见md_nraise参数。
            - rescaling: 速度重标方法1，具体细节参见md_tolerance参数。
            - rescale_v: 速度重标方法2，具体细节参见md_nraise参数。
        md_pmode (Literal['iso', 'aniso', 'tri']) : 可选。基于Nose-Hoover风格非哈密顿方程的NPT系综中晶胞涨落模式，默认为'iso'。
            - iso: 晶格的三个对角线元素各向同性地涨落。
            - aniso: 晶格的三个对角线元素各向异性地涨落。
            - tri: 晶格必须是下三角矩阵，六个自由度都涨落。
        md_pcouple (Literal['none', 'xy', 'xz', 'yz', 'xyz']) : 可选。基于Nose-Hoover风格非哈密顿方程的NPT系综中，耦合的晶格向量将按比例缩放，默认为'none'。
            - none: 三个晶格向量独立缩放。
            - xyz: 晶格向量x、y和z按比例缩放。
            - xy: 晶格向量x和y按比例缩放。
            - xz: 晶格向量x和z按比例缩放。
            - yz: 晶格向量y和z按比例缩放。
        md_dumpfreq (int) : 可选。分子动力学计算中OUT.${suffix}/MD_dump的输出频率，默认为1。
            对于非常长的从头算MD计算，增加md_dumpfreq可以帮助减小MD_dump的大小。
        md_seed (int) : 可选。用于初始化分子动力学计算中随机数的随机种子，默认为-1。
            - < 0: 不调用srand()函数。
            - >= 0: 调用函数srand(md_seed)。
        n_cpu (int, optional): 可选，默认值为6；当设置了n_gpu时，建议设为n_gpu*6。
        n_gpu (Literal[0,1], optional): 可选，GPU卡数，默认值为1；0表示CPU模式。除非用户要求，不开启多卡并行
        mpi_mode (Literal[0, 1], optional): 可选，MPI并行开关，默认值为1。1启用MPI并行，0仅OpenMP并行。
        
    Raises:
        FileNotFoundError: 如果ABACUS计算任务目录不存在，或者目录下没有必要的文件（如INPUT, STRU, KPT等）。
        RuntimeError: 如果ABACUS计算任务执行失败或返回错误。
    """
    DISPLAY_NAME = "ABACUS 分子动力学计算工具"
    CONDA_ENV = 'abacus-env'
    NETWORK = False
    collection_name = "ABACUS"
    PARTITION = "gpu"
    CPU = 6
    GPU = 1
    MEM_PER_CPU = 4000
    LEVEL = 2
    
    def call(self, kwargs):
        try:
            from abacusagent.modules.submodules.md import abacus_run_md
        except ImportError as e:
            raise ImportError("Cannot properly import modules from abacus-agent-tools, please check !") from e

        cwd = os.getcwd()
        
        # 解析参数
        abacus_inputs_dir = kwargs["args"].get("abacus_inputs_dir")
        md_type = kwargs["args"].get("md_type", "nve")
        md_nstep = kwargs["args"].get("md_nstep", 10)
        md_dt = kwargs["args"].get("md_dt", 1.0)
        md_tfirst = kwargs["args"].get("md_tfirst", 300.0)
        md_tlast = kwargs["args"].get("md_tlast", 300.0)
        md_thermostat = kwargs["args"].get("md_thermostat", "nhc")
        md_pmode = kwargs["args"].get("md_pmode", "iso")
        md_pcouple = kwargs["args"].get("md_pcouple", "none")
        md_dumpfreq = kwargs["args"].get("md_dumpfreq", 1)
        md_seed = kwargs["args"].get("md_seed", -1)
        n_cpu = kwargs["args"].get("n_cpu", self.CPU)
        n_gpu = kwargs["args"].get("n_gpu", self.GPU)
        mpi_mode = kwargs['args'].get('mpi_mode', 1)
        
        # 设置计算环境
        setting_abacus_calc_env(n_cpu=n_cpu, n_gpu=n_gpu, mpi_mode=mpi_mode)
        
        if not abacus_inputs_dir:
            raise FileNotFoundError("必须提供有效的ABACUS计算任务目录")
        abacus_inputs_dir_used = Path(abacus_inputs_dir).absolute()
        if not abacus_inputs_dir_used.exists() or not abacus_inputs_dir_used.is_dir():
            raise FileNotFoundError(f"ABACUS计算任务目录不存在或不可用：{str(abacus_inputs_dir_used)}")
        
        try:
            # 调用abacus-agent-tools进行分子动力学计算
            abacus_run_md_results = abacus_run_md(
                abacus_inputs_dir = abacus_inputs_dir_used,
                md_type = md_type,
                md_nstep = md_nstep,
                md_dt = md_dt,
                md_tfirst = md_tfirst,
                md_tlast = md_tlast,
                md_thermostat = md_thermostat,
                md_pmode = md_pmode,
                md_pcouple = md_pcouple,
                md_dumpfreq = md_dumpfreq,
                md_seed = md_seed
            )
        except Exception as e:
            raise RuntimeError(f"调用abacus-agent-tools开展ABACUS分子动力学计算任务时失败！错误信息：{e}")
        else:
            # 提取abacus_run_md工具函数的返回结果
            # 返回结果包含：md_work_path(分子动力学计算工作目录路径), md_traj_file(ASE轨迹文件的完整路径),
            # traj_frame_nums(轨迹文件包含的帧数), normal_end(计算是否正常结束的布尔值)
            # 如果计算失败，返回结果包含：message(错误信息)
            if "message" in abacus_run_md_results:
                raise RuntimeError(f"分子动力学计算过程中出现错误：{abacus_run_md_results['message']}")
            else:
                md_work_path = abacus_run_md_results["md_work_path"]
                md_traj_file = abacus_run_md_results["md_traj_file"]
                traj_frame_nums = abacus_run_md_results["traj_frame_nums"]
                normal_end = abacus_run_md_results["normal_end"]
                
                # Plot MD results if calculation finished normally
                if normal_end and md_traj_file and os.path.exists(md_traj_file):
                    print(f"Generating MD analysis plots from {md_traj_file}...")
                    plot_md_results(
                        traj_file=md_traj_file,
                        output_dir=md_work_path,
                        dt=md_dt,
                        dump_freq=md_dumpfreq
                    )

                rel_work = os.path.relpath(str(md_work_path), cwd)
                rel_traj = os.path.relpath(str(md_traj_file), cwd)
                
                print("\n### ABACUS 分子动力学报告")
                print(f"**工作目录**: {rel_work}")
                
                print("\n#### 计算状态\n")
                print("| 指标 | 数值 |")
                print("| :--- | :--- |")
                print(f"| 正常结束 | {'是' if normal_end else '否'} |")
                print(f"| 轨迹帧数 | {traj_frame_nums} |")
                print(f"| 轨迹文件 | {rel_traj} |\n")
                
                kwargs['tool_data'] = {
                    'md_work_path': rel_work,
                    'md_traj_file': rel_traj,
                }
                if md_work_path:
                    os.chdir(cwd)
                    register_path(self, kwargs, 'work_dir', os.path.relpath(str(md_work_path), cwd))
    
    def inputShow(self, **kwargs):
        return f"开展ABACUS分子动力学计算任务，任务输入参数为{kwargs['args']}，该任务计算需要一定时间，用户可以新开一个对话窗口执行其他任务。"

    def outputShow(self, kwargs):
        files = []
        tool_data = kwargs.get('tool_data', {})
        md_work_path = tool_data.get('md_work_path')
        if md_work_path and os.path.exists(md_work_path):
            abacus_log_file = os.path.join(md_work_path, 'abacus.log')
            if os.path.exists(abacus_log_file):
                files.append(abacus_log_file)
            abacus_out_dir = os.path.join(md_work_path, 'OUT.ABACUS')
            if os.path.exists(abacus_out_dir):
                important_files = ['STRU_ION_D', 'STRU_NOW.cif']
                for file_name in important_files:
                    file_path = os.path.join(abacus_out_dir, file_name)
                    if os.path.exists(file_path):
                        files.append(file_path)
                running_log_files = glob.glob(os.path.join(abacus_out_dir, 'running_*.log'))
                files.extend([p for p in running_log_files if os.path.exists(p)])
            
            # Add MD plots
            # Include individual PNG plots and the combined PDF
            plot_patterns = ['*.png', '*.pdf']
            for pattern in plot_patterns:
                plot_files = glob.glob(os.path.join(md_work_path, pattern))
                files.extend([p for p in plot_files if os.path.exists(p)])
                    
        return f"{kwargs['stdout']}", files
    
    def summary(self, kwargs):
        report = "stdout: " + kwargs["stdout"] + "\n" + "stderr: " + kwargs["stderr"] + "\n"
        return f"ABACUS分子动力学计算任务执行情况：{report}，请你总结任务完成情况，提炼展示关键信息，并与用户进行对话沟通下一步细节！"
    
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
