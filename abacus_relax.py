
from adam_community.tool import Tool
import os
import glob
from pathlib import Path
from utils.env_setting import setting_abacus_calc_env
from utils.path_registry import register_path
from utils.plot_post import plot_relax_results
from abacustest.lib_prepare.abacus import ReadInput


def _safe_optional_float(value, field_name: str):
    """将可选数值安全转为 float；缺失时返回 None。"""
    if value in (None, "", "None"):
        return None
    try:
        return float(value)
    except Exception as e:
        raise ValueError(f"INPUT 参数 {field_name} 无法转换为浮点数：{value}") from e


class abacus_worker_relax(Tool, calltype="python"):
    """
    用于执行ABACUS结构优化(relax)和晶格结构优化(cell-relax)任务的 L2 工具。当用户需要优化结构或优化晶格时，该工具可基于准备好的ABACUS计算任务输入出发，完成结构优化任务。包括如下步骤：
    1. 指定计算输入参数，其中大多数参数直接来自INPUT文件。
    2. 进行ABACUS结构优化(relax)或晶格结构优化(cell-relax)计算。
    3. 收集优化计算结果。
    4. 提取优化结果中的结构信息，直接准备下一个ABACUS计算任务输入。
    
    Args:
        abacus_inputs_dir (str) :  [PATH_REQUIRED] 必需。ABACUS计算任务目录，其中至少需要包含ABACUS的输入文件INPUT, STRU, KPT，以及赝势和轨道文件，这些文件通过ABACUS输入文件生成器准备好。
        fixed_axes (str, optional):  可选。指定晶格结构优化的固定与约束，默认值为None；可选值包括：None, 'volume', 'shape', 'a', 'b', 'c', 'ab', 'ac', 'bc'。仅当开展cell-relax时有效，且仅当用户约束要求时才设置。
            - None: relax all axes (default)
            - volume: relax with fixed volume
            - shape: relax with fixed shape but changing volume (i.e. only lattice constant changes)
            - a: fix a axis
            - b: fix b axis
            - c: fix c axis
            - ab: fix both a and b axes
            - ac: fix both a and c axes
            - bc: fix both b and c axes  
        n_cpu (int, optional): 可选，默认值为6；当设置了n_gpu时，建议设为n_gpu*6。
        n_gpu (Literal[0,1], optional): 可选，GPU卡数，默认值为1；0表示CPU模式。除非用户要求，不开启多卡并行
        mpi_mode (Literal[0, 1], optional): 可选，MPI并行开关，默认值为1。1启用MPI并行，0仅OpenMP并行。
        note (str): 由AI命名的任务备注，用于标识本次执行的具体任务点（例如 "NiO_FM_relax" 或 "NiO_AFM_cell-relax"）。
    
    Raises:
        FileNotFoundError: 如果ABACUS计算任务目录不存在，或者目录下没有必要的文件（如INPUT, STRU, KPT等）。
        RuntimeError: 如果ABACUS计算任务执行失败或返回错误。
        
    """
    DISPLAY_NAME = "ABACUS结构优化工具"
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
            from abacusagent.modules.submodules.relax import abacus_do_relax
        except ImportError as e:
            raise ImportError("Cannot properly import modules from abacus-agent-tools, please check !") from e
        
        cwd = os.getcwd()

        abacus_inputs_dir = kwargs["args"].get("abacus_inputs_dir")
        fixed_axes = kwargs["args"].get("fixed_axes", None)
        n_cpu = kwargs['args'].get('n_cpu', self.CPU)
        n_gpu = kwargs['args'].get('n_gpu', self.GPU)
        mpi_mode = kwargs['args'].get('mpi_mode', 1)
        
        setting_abacus_calc_env(n_cpu=n_cpu, n_gpu=n_gpu, mpi_mode=mpi_mode)
        
        if not abacus_inputs_dir:
            raise FileNotFoundError("必须提供有效的ABACUS计算任务目录")
        abacus_inputs_dir = Path(abacus_inputs_dir).absolute()
        if not abacus_inputs_dir.exists() or not abacus_inputs_dir.is_dir():
            raise FileNotFoundError(f"ABACUS计算任务目录不存在或不可用：{str(abacus_inputs_dir)}")
        
        # Parse INPUT file to determine relax type and thresholds
        input_file = abacus_inputs_dir / "INPUT"
        if not input_file.exists():
            raise FileNotFoundError(f"ABACUS计算任务目录中缺少 INPUT 文件：{str(input_file)}")

        input_param = ReadInput(str(input_file))
        calculation = input_param.get("calculation", "relax")
        max_steps = int(input_param.get("relax_nmax", 100))

        if calculation not in ["relax", "cell-relax"]:
            print(f"Warning: calculation type is '{calculation}', treating as 'relax'.")
            calculation = "relax"

        relax_cell = True if calculation == "cell-relax" else False

        # Determine thresholds for plotting / downstream task
        force_thr_ev = _safe_optional_float(input_param.get("force_thr_ev", None), "force_thr_ev")
        if relax_cell:
            stress_thr_kbar = _safe_optional_float(input_param.get("stress_thr", None), "stress_thr")
            if stress_thr_kbar is None:
                print("Warning: cell-relax 任务未在 INPUT 中显式设置 stress_thr，将使用下游工具默认行为。")
        else:
            # 普通 relax 不应因缺失 stress_thr 而失败
            stress_thr_kbar = None
        
        try:
            abacus_do_relax_results = abacus_do_relax(
                abacus_inputs_dir = abacus_inputs_dir,
                force_thr_ev = force_thr_ev,
                stress_thr_kbar = stress_thr_kbar,
                max_steps = max_steps,
                relax_cell = relax_cell,
                fixed_axes = fixed_axes,
                relax_method = None,
                relax_new = True,
            )
        except Exception as e:
            raise RuntimeError(f"调用abacus-agent-tools开展ABACUS结构优化任务时失败！错误信息：{e}")
        else:
            if "message" in abacus_do_relax_results:
                raise RuntimeError(f"ABACUS结构优化任务执行失败！{abacus_do_relax_results['message']}")
            results = abacus_do_relax_results

        job_path = abacus_do_relax_results['job_path']
        new_abacus_inputs_dir = abacus_do_relax_results['new_abacus_inputs_dir']
        abacus_log_file = 'abacus.log'
        abacus_out_dir = 'OUT.ABACUS'
        abacus_outputs = glob.glob(os.path.join(job_path, abacus_out_dir, '*'))
        abacus_outputs = [os.path.basename(i) for i in abacus_outputs]

        rel_job_path = os.path.relpath(str(job_path), cwd)
        rel_out_dir = os.path.relpath(str(os.path.join(job_path, abacus_out_dir)), cwd)
        rel_new_dir = os.path.relpath(str(new_abacus_inputs_dir), cwd)
        
        kwargs['tool_data'] = {
            'job_path': rel_job_path,
            'relaxed_inputs_dir': rel_new_dir,
        }
        
        print("\n### ABACUS 结构优化报告\n")
        print(f"**工作目录**: {rel_job_path}")
        
        # Status header
        # converged flag have bug for cell-relax, change for an approximate way
        converged = results.get('relax_converge', None)
        current_steps = results.get('relax_steps', None)
        normal_end = results.get('normal_end', None)
        if converged:
            print("**结构优化收敛状态**: ✅ 已收敛")
        else:
            if isinstance(current_steps, int) and current_steps >= max_steps:
                print("**结构优化收敛状态**: ❌ 未收敛")
            else:
                print("**结构优化收敛状态**: 未知")
        
        
        energies = results.get('energies', [])
        max_forces = results.get('largest_gradient', [])
        max_stresses = results.get('largest_gradient_stress', [])

        # Metrics Table
        print("\n#### 关键指标\n")
        print("| 指标 | 数值 |")
        print("| :--- | :--- |")
        print(f"| 正常结束 | {normal_end} |")
        print(f"| 优化类型 | {calculation} |")
        if energies and isinstance(energies, list) and len(energies) > 0:
             print(f"| 初始能量 | {energies[0]:.6f} eV |")
             print(f"| 最终能量 | {energies[-1]:.6f} eV |")
             print(f"| 能量变化 | {energies[-1] - energies[0]:.6f} eV |")
        else:
            print("| 能量变化 | N/A |")
        if max_forces and isinstance(max_forces, list) and len(max_forces) > 0:
            print(f"| 初始最大原子受力 | {max_forces[0]:.3f} eV/Å |")
            print(f"| 最终最大原子受力 | {max_forces[-1]:.3f} eV/Å |")
        else:
            print("| 最大原子受力 | N/A |")
        if max_stresses and isinstance(max_stresses, list) and len(max_stresses) > 0:
            print(f"| 初始最大晶格应力 | {max_stresses[0]:.3f} KBar |")
            print(f"| 最终最大晶格应力 | {max_stresses[-1]:.3f} KBar |")
        else:
            print("| 最大晶格应力 | N/A |")

        print(f"| 优化步数 | {current_steps} |\n")
        # Plot results
        try:
            plot_relax_results(
                output_dir=job_path,
                energies=energies,
                max_forces=max_forces,
                max_stresses=max_stresses,
                force_thr=force_thr_ev,
                stress_thr=stress_thr_kbar
            )
            print(f"**可视化报告**: 已生成能量、受力（及应力）变化曲线图于 {rel_job_path} 目录。")
        except Exception as e:
            print(f"**可视化警告**: 绘图失败: {e}")

        print(f"**日志文件**: {abacus_log_file}")
        print(f"**输出目录**: {rel_out_dir}")
        print(f"**输出目录下的输出文件**: {abacus_outputs}")

        if converged is not False:
            print(f"\n#### 下一步\n")
            print(f"新计算输入目录已准备于: {rel_new_dir}")
            print(f"输入文件内容：{os.listdir(rel_new_dir)}")
            print("此目录STRU为优化后结构，可用于进行进一步建模，或从此目录出发进行进一步的性质计算（能带/态密度/声子等）。")

        os.chdir(cwd)
        register_path(self, kwargs, 'work_dir', rel_job_path)
        register_path(self, kwargs, 'outputs_dir', rel_out_dir)
        register_path(self, kwargs, 'new_inputs_dir', rel_new_dir)



    def inputShow(self, **kwargs):
        return f"开始进行针对ABACUS（晶格）结构优化任务的输入参数调整，任务计算和计算结果收集整理，任务输入参数为{kwargs['args']}，该任务计算需要一定时间，用户可以新开一个对话窗口执行其他任务。"
    
    def outputShow(self, kwargs):
        files = []
        tool_data = kwargs.get('tool_data', {})
        
        job_path = tool_data.get('job_path')
        if job_path and os.path.exists(job_path):
            abacus_log_file = str(Path(job_path) / 'abacus.log')
            if os.path.exists(abacus_log_file):
                files.append(abacus_log_file)
            abacus_out_dir = str(Path(job_path) / 'OUT.ABACUS')
            if os.path.exists(abacus_out_dir):
                important_files = ['STRU_ION_D', 'STRU_NOW.cif']
                for file_name in important_files:
                    file_path = os.path.join(abacus_out_dir, file_name)
                    if os.path.exists(file_path):
                        files.append(file_path)
                running_log_files = glob.glob(os.path.join(abacus_out_dir, 'running_*.log'))
                files.extend([p for p in running_log_files if os.path.exists(p)])
            
            # Include individual PNG plots and the combined PDF
            plot_patterns = ['*.png', '*.pdf']
            for pattern in plot_patterns:
                plot_files = glob.glob(os.path.join(job_path, pattern))
                files.extend([p for p in plot_files if os.path.exists(p)])
        
        return f"{kwargs['stdout']}", files
    
    def summary(self, kwargs):
        report = "stdout: " + kwargs["stdout"] + "\n" + "stderr: " + kwargs["stderr"] + "\n"
        return f"ABACUS结构优化任务执行情况：{report}，请你总结任务完成情况，提炼展示关键信息，并与用户进行对话沟通下一步细节"
    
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
