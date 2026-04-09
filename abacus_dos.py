from adam_community.tool import Tool
import os
import glob
from pathlib import Path
from typing import Dict, Any, List, Literal
from utils.env_setting import setting_abacus_calc_env
from utils.path_registry import register_path

class abacus_worker_dos(Tool, calltype="python"):
    """
    用于执行ABACUS计算态密度DOS和投影态密度PDOS的L2工具，该工具可从准备好的ABACUS计算任务输入出发，在输入文件目录下开展完整的ABACUS DOS和PDOS计算任务。注意，用于计算DOS的结构一般是结构优化后的结构。
    
    Args:
        abacus_inputs_dir (str) : [PATH_REQUIRED] 必需。 ABACUS计算任务目录，其中至少需要包含ABACUS的输入文件INPUT, STRU, KPT, 赝势和轨道文件，这些文件通过ABACUS输入文件生成器准备好。
        note (str): 必需。由AI命名的任务备注，用于标识本次执行的具体任务点（例如 "Fe_dos"）。
        pdos_mode (Literal['species', 'species+shell', 'species+orbital'], optional) : 可选。指定投影态密度(PDOS)的作图模式，默认值为'species+shell'，可选项如下：
            - "species": 任何元素种类的总PDOS将绘制在一张图中。
            - "species+shell": 任何元素种类的任何壳层（s, p, d, f, g,...）的PDOS将被绘制。同一元素种类同一壳层的PDOS将绘制在一个子图中。
            - "species+orbital": 将绘制轨道分辨的PDOS。同一元素种类同一壳层中的轨道PDOS将绘制在一个子图中。
        dos_edelta_ev (float) : 可选。以电子伏特(eV)为单位的态密度(DOS)输出步长，默认值为0.01。
        dos_sigma (float) : 可选。获取展宽态密度(DOS)时高斯因子的宽度，单位为电子伏特(eV)，默认值为0.07。
        dos_scale (float) : 可选。当未设置dos_emin_ev和dos_emax_ev参数时，DOS输出的能量范围定义为(emax-emin)*(1+dos_scale)，以(emax+emin)/2为中心，默认值为0.01。
        dos_emin_ev (float) : 可选。态密度(DOS)的最小能量范围，单位为电子伏特(eV)，默认为None。
        dos_emax_ev (float) : 可选。态密度(DOS)的最大能量范围，单位为电子伏特(eV)，默认为None。
        dos_nche (int) : 可选。使用随机密度泛函理论(SDFT)计算态密度(DOS)时切比雪夫展开的阶数，默认为None。
        n_cpu (int, optional): 可选，默认值为6；当设置了n_gpu时，建议设为n_gpu*6。
        n_gpu (Literal[0,1], optional): 可选，GPU卡数，默认值为1；0表示CPU模式。除非用户要求，不开启多卡并行
        mpi_mode (Literal[0, 1], optional): 可选，MPI并行开关，默认值为1。1启用MPI并行，0仅OpenMP并行。
            
    Raises:
        FileNotFoundError: 如果ABACUS计算任务目录不存在，或者目录下没有必要的文件（如INPUT, STRU, KPT等）。
        RuntimeError: 如果ABACUS计算任务执行失败或返回错误。
    """
    
    DISPLAY_NAME = "ABACUS态密度计算工具"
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
            from abacusagent.modules.submodules.dos import abacus_dos_run
        except ImportError as e:
            raise ImportError("Cannot properly import modules from abacus-agent-tools, please check !") from e
        
        cwd = os.getcwd()
        

        # init parameters
        abacus_inputs_dir = kwargs['args'].get("abacus_inputs_dir")
        pdos_mode = kwargs['args'].get("pdos_mode", "species+shell")
        dos_edelta_ev = kwargs['args'].get("dos_edelta_ev", 0.01)
        dos_sigma = kwargs['args'].get("dos_sigma", 0.07)
        dos_scale = kwargs['args'].get("dos_scale", 0.01)
        dos_emin_ev = kwargs['args'].get("dos_emin_ev", None)
        dos_emax_ev = kwargs['args'].get("dos_emax_ev", None)
        dos_nche = kwargs['args'].get("dos_nche", None)
        n_cpu = kwargs['args'].get('n_cpu', self.CPU)
        n_gpu = kwargs['args'].get('n_gpu', self.GPU)
        mpi_mode = kwargs['args'].get('mpi_mode', 1)
        
        setting_abacus_calc_env(n_cpu=n_cpu, n_gpu=n_gpu, mpi_mode=mpi_mode)

        if not abacus_inputs_dir:
            raise FileNotFoundError("必须提供有效的ABACUS计算任务目录")
        abacus_inputs_dir_used = Path(abacus_inputs_dir).absolute()
        if not abacus_inputs_dir_used.exists() or not abacus_inputs_dir_used.is_dir():
            raise FileNotFoundError(f"ABACUS计算任务目录不存在或不可用：{str(abacus_inputs_dir_used)}")


        abacus_dos_run_results = abacus_dos_run(
            abacus_inputs_dir = abacus_inputs_dir_used,
            pdos_mode = pdos_mode,
            dos_edelta_ev = dos_edelta_ev,
            dos_sigma = dos_sigma,
            dos_scale = dos_scale,
            dos_emin_ev = dos_emin_ev,
            dos_emax_ev = dos_emax_ev,
            dos_nche = dos_nche)

        if not isinstance(abacus_dos_run_results, dict):
            raise RuntimeError("DOS计算返回结果格式不合法")
        if abacus_dos_run_results.get("message"):
            raise RuntimeError(str(abacus_dos_run_results["message"]))

        dos_picture = abacus_dos_run_results.get("dos_fig_path")
        pdos_fig_path = abacus_dos_run_results.get("pdos_fig_path")
        scf_work_path = abacus_dos_run_results.get("scf_work_path")
        nscf_work_path = abacus_dos_run_results.get("nscf_work_path")

        rel_dos_picture = os.path.relpath(str(dos_picture), cwd) if dos_picture else None
        rel_pdos_fig = None
        if isinstance(pdos_fig_path, list):
            rel_pdos_fig = [os.path.relpath(str(p), cwd) for p in pdos_fig_path]
        elif pdos_fig_path:
            rel_pdos_fig = os.path.relpath(str(pdos_fig_path), cwd)
        rel_scf_work = os.path.relpath(str(scf_work_path), cwd) if scf_work_path else None
        rel_nscf_work = os.path.relpath(str(nscf_work_path), cwd) if nscf_work_path else None
        kwargs['tool_data'] = {
            'dos_fig_path': rel_dos_picture,
            'pdos_fig_path': rel_pdos_fig,
            'scf_work_path': rel_scf_work,
            'nscf_work_path': rel_nscf_work,
        }

        print("\n### ABACUS 态密度(DOS/PDOS)报告")
        
        print("\n#### 工作目录")
        if rel_scf_work:
            print(f"- **SCF**: {rel_scf_work}")
        if rel_nscf_work:
            print(f"- **NSCF**: {rel_nscf_work}")

        print("\n#### 生成图表\n")
        print("| 类型 | 文件 |")
        print("| :--- | :--- |")
        if rel_dos_picture:
            print(f"| DOS 图 | {os.path.basename(rel_dos_picture)} |")
        if rel_pdos_fig:
            if isinstance(rel_pdos_fig, list):
                for p in rel_pdos_fig:
                    print(f"| PDOS 图 | {os.path.basename(p)} |")
            else:
                print(f"| PDOS 图 | {os.path.basename(rel_pdos_fig)} |")

        if scf_work_path:
            os.chdir(cwd)
            register_path(self, kwargs, 'work_dir', os.path.relpath(str(scf_work_path), cwd))
        if nscf_work_path:
            os.chdir(cwd)
            register_path(self, kwargs, 'work_dir', os.path.relpath(str(nscf_work_path), cwd))
            
    def inputShow(self, **kwargs):
        return f"开始进行基于ABACUS的态密度计算任务。任务输入参数为{kwargs['args']}，该任务计算需要一定时间，用户可以新开一个对话窗口执行其他任务。"
    
    def outputShow(self, kwargs):
        files = []
        tool_data = kwargs.get('tool_data', {})
        if tool_data.get('dos_fig_path') and os.path.exists(tool_data.get('dos_fig_path')):
            files.append(tool_data.get('dos_fig_path'))
        
        pdos_figs = tool_data.get('pdos_fig_path')
        if pdos_figs:
            if isinstance(pdos_figs, list):
                files.extend([f for f in pdos_figs if os.path.exists(f)])
            elif isinstance(pdos_figs, str) and os.path.exists(pdos_figs):
                files.append(pdos_figs)
        
        for key in ('scf_work_path', 'nscf_work_path'):
            w = tool_data.get(key)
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
        return f"ABACUS态密度计算任务执行情况：{report}，请你总结任务完成情况，提炼展示关键信息，提醒用户查看态密度图，完成对ABACUS的引用，并询问用户是否还有其他计算任务需求。"
    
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
