from adam_community.tool import Tool
import os
import glob
import json
import time
import time
from pathlib import Path
from typing import Dict, Any, List, Optional, Literal
from utils.env_setting import setting_abacus_calc_env
from utils.path_registry import register_path

class abacus_basic_data_collector(Tool, calltype="python"):
    """
    用于收集ABACUS的计算结果的 L1 工具，该工具能按照用户指定的指标收集ABACUS计算结果。该工具一般用于收集SCF、结构优化和分子动力学计算结果。其余 L2 性质计算工具自带结果收集和总结功能，无需调用该工具。
    
    Args:
        abacus_outputs_dir (str) : [PATH_REQUIRED] 必需。 已完成计算的ABACUS计算任务路径，其中需要包含ABACUS的输入文件（INPUT，STRU文件），ABACUS标准输出文件，和包含ABACUS计算输出的文件夹（OUT.xxxx）。
        note (str): 必需。由AI命名的任务备注，用于标识本次执行的具体任务点（例如"Fe_collect"）。
        metrics (List[str]) : 必需。ABACUS计算结果的指标名称列表，默认值为`["normal_end", "converge", "energy", "total_time"]`。列表元素包括：
            - version: ABACUS的版本号。
            - ncore: 计算所用MPI进程数。
            - omp_num: 计算所用OpenMP线程数。
            - normal_end: 计算任务是否正常结束。
            - INPUT (dict) : 存储OUT.xxx/INPUT文件的字典。
            - kpt (list) : KPT文件中的K点设置。
            - fft_grid: 计算电荷和势能的FFT网格。
            - nbase: LCAO基组数目。
            - nbands: 能带数目。
            - nkstot: K点总数目。
            - ibzk: 不可约K点数目。
            - natom: 体系结构总原子数。
            - nelec: 体系结构总电子数。
            - nelec_dict: 体系每个物种的电子数字典。
            - point_group: 体系点群。
            - point_group_in_space_group: 体系空间群中的点群。
            - converge: SCF是否收敛。
            - total_mag: 体系总磁矩，单位为 Bohr mag/cell。
            - absolute_mag: 体系绝对磁矩，单位为 Bohr mag。
            - energy: 体系总电子能，单位为 eV。
            - energy_ks: 体系的KohnSham能量（即sigma->0时的电子能)，单位为eV。
            - energies: 每步离子步的总电子能列表。
            - volume: 体系晶胞体积，单位为 Angstrom^3。
            - efermi: 体系费米能，单位为 eV。如果nupdown被设置，则这一费米能会有两个值，第一个值代表自旋向上电子的费米能，第二个值代表自旋向下电子的费米能。
            - energy_per_atom: 体系总电子能除以体系原子数，单位为 eV。
            - force: list[3*natoms], 原子受力列表，代表体系的原子受力。对于relax和md任务而言，该参数给出最后一个结构的原子受力。
            - forces: list, 每步离子步的原子受力二维列表，列表维度为(nstep, 3*natom)
            - stress: list[9], 代表体系的晶格应力张量, 顺序为xx, xy, xz, yx, yy, yz, zx, zy, zz。对于relax和md任务而言，该参数给出最后一个结构的晶格应力。
            - virial: list[9], 代表体系的维里张量，其值为stress和volume的乘积。对于relax和md任务而言，该参数给出最后一个结构的维里。
            - pressure: 体系的压力，单位为 kbar。
            - stresses: list, 每步离子步的晶格应力张量二维列表，列表维度为(nstep, 9)。
            - virials: list, 每步离子步的维里张量二维列表，列表维度为(nstep, 9)。
            - pressures: list, 每步离子步的体系压力列表，单位为 kbar。
            - largest_gradient: list, 每步离子步的最大受力，单位为 eV/Angstrom。
            - band: list, 体系的能带，维度为 (nspin, nk, nband)。
            - band_weight: list, 体系的能带权重，维度为 (nspin, nk, nband)。
            - band_plot: 是否做能带结构图，其值为能带图的文件名。
            - band_gap: 体系能隙。
            - total_time: 计算任务总运行时间。
            - stress_time: 计算晶格应力所用时间。
            - force_time: 计算原子受力所用时间。
            - scf_time: 做SCF电子结构自洽所用时间，即单步离子步的电子步总时间。
            - scf_time_each_step：list, SCF每步电子步用时。
            - step1_time: 第一步SCF所用时间。
            - scf_steps: SCF总步数。
            - atom_mags: list of list, 每步离子步对应结构的原子磁矩。
            - atom_mag: list, 最后一步离子步的原子磁矩。
            - atom_elec: list of list of each atom. Each atom list is a list of each orbital, and each orbital is a list of each spin。
            - atom_orb_elec: list of list of each atom. Each atom list is a list of each orbital, and each orbital is a list of each spin。
            - atom_mag_u: list of a dict, the magnization of each atom calculated by occupation number. Only the last SCF step.
            - atom_elec_u: list of a dict with keys are atom index, atom label, and electron of U orbital.
            - drho: list, drho of each scf step
            - denergy: list, denergy of each scf step
            - denergy_womix: list, denergy (calculated by rho without mixed) of each scf step
            - drho_last: drho of the last scf step
            - denergy: [], denergy of each scf step
            - denergy_last: denergy of the last scf step
            - denergy_womix: [], denergy (calculated by rho without mixed) of each scf step
            - denergy_womix_last: float, denergy (calculated by rho without mixed) of last scf step
            - lattice_constant: a list of six float which is a/b/c,alpha,beta,gamma of cell. If has more than one ION step, will output the last one.
            - lattice_constants: a list of list of six float which is a/b/c,alpha,beta,gamma of cell
            - cell: [[],[],[]], two-dimension list, unit in Angstrom. If is relax or md, will output the last one.
            - cells: a list of [[],[],[]], which is a two-dimension list of cell vector, unit in Angstrom.
            - cell_init: [[],[],[]], two-dimension list, unit in Angstrom. The initial cell
            - coordinate: [[],..], two dimension list, is a cartesian type, unit in Angstrom. If is relax or md, will output the last one
            - coordinate_init: [[],..], two dimension list, is a cartesian type, unit in Angstrom. The initial coordinate
            - element: list[], a list of the element name of all atoms。
            - label: list[], a list of atom label of all atoms。
            - element_list: same as element
            - label_list: same as label
            - pdos: a dict, keys are 'energy' and 'orbitals', and 'orbitals' is a list of dict which is (index,species,l,m,z,data), dimension of data is nspin*ne
            - charge: list, the charge of each atom.
            - charge_spd: list of list, the charge of each atom spd orbital.
            - atom_mag_spd: list of list, the magnization of each atom spd orbital.
            - relax_converge: 结构优化是否收敛。
            - relax_steps: 总结构优化步数（总离子步数）
            - ds_lambda_step: a list of DeltaSpin converge step in each SCF step.
            - ds_lambda_rms: a list of DeltaSpin RMS in each SCF step.
            - ds_mag: a list of list, each element list is for each atom. Unit in uB.
            - ds_mag_force: a list of list, each element list is for each atom. Unit in eV/uB.
            - ds_time: a list of the total time of inner loop in deltaspin for each scf step.
            - mem_vkb: the memory of VNL::vkb, unit it MB.
            - mem_psipw: the memory of PsiPW, unit it MB.

    Raises:
        IOError: 若是读入ABACUS计算结果失败
        RuntimeError: 如果在使用abacustest收集计算结果时出现错误。
    """
    
    DISPLAY_NAME = "ABACUS计算结果收集工具"
    CONDA_ENV = 'abacus-env'
    NETWORK = False
    collection_name = "ABACUS"
    PARTITION = "cpu"
    SIF = "abacus:1.0.5"
    LEVEL = 1
    
    def call(self, kwargs):
        try:
            from abacusagent.modules.submodules.abacus import abacus_collect_data
        except ImportError as e:
            raise ImportError("Cannot properly import modules from abacus-agent-tools, please check !") from e
        
        cwd = os.getcwd()
        
        
        abacus_outputs_dir = kwargs['args'].get('abacus_outputs_dir')
        metrics = kwargs['args'].get('metrics', ["normal_end", "converge", "energy", "total_time"])

        abacus_outputs_dir_used = Path(abacus_outputs_dir).absolute()
        if not abacus_outputs_dir:
            raise FileNotFoundError("必须提供有效的ABACUS计算输出目录")
        if not abacus_outputs_dir_used.exists() or not abacus_outputs_dir_used.is_dir():
            raise FileNotFoundError(f"ABACUS计算输出目录不存在或不可用：{str(abacus_outputs_dir_used)}")

        abacus_collect_data_results = abacus_collect_data(
            abacus_outputs_dir=abacus_outputs_dir_used,
            metrics=metrics)
        if not isinstance(abacus_collect_data_results, dict):
            raise RuntimeError("计算结果收集返回结果格式不合法")
        if abacus_collect_data_results.get("message"):
            raise RuntimeError(f"ABACUS计算结果收集过程中出现错误：{abacus_collect_data_results['message']}")

        collected_metrics = abacus_collect_data_results['collected_metrics']
        data_summary_file_abs = str(Path(abacus_outputs_dir_used) / 'metrics.json')
        
        # 持久化与更新策略
        existing_metrics = {}
        if os.path.exists(data_summary_file_abs):
            try:
                with open(data_summary_file_abs, 'r') as f:
                    existing_metrics = json.load(f)
            except Exception as e:
                print(f"Warning: 读取已存在的metrics.json失败: {e}，将创建新文件。")
        
        # 保守更新：按键更新或追加，记录时间戳
        existing_metrics.update(collected_metrics)
        existing_metrics['last_updated'] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        
        try:
            with open(data_summary_file_abs, 'w') as f:
                json.dump(existing_metrics, f, indent=4, ensure_ascii=False)
        except Exception as e:
             raise RuntimeError(f"写入metrics.json失败: {e}")

        rel_outputs_dir = os.path.relpath(str(abacus_outputs_dir), cwd)
        rel_metrics = os.path.relpath(str(data_summary_file_abs), cwd)
        kwargs['tool_data'] = {
            'data_summary_file': rel_metrics
        }
        
        print("\n### ABACUS 数据收集报告\n")
        print(f"**工作目录**: {rel_outputs_dir}")
        print(f"**数据文件**: {rel_metrics}")
        
        print("\n#### 收集到的数据\n")
        print("| 键 | 值 |")
        print("| :--- | :--- |")
        
        # Display a subset of important metrics if available
        important_keys = ["normal_end", "converge", "energy", "total_time", "band_gap", "volume"]
        for key in important_keys:
            if key in collected_metrics:
                val = collected_metrics[key]
                if isinstance(val, (int, float)):
                     # Format numbers nicely
                     if isinstance(val, float) and abs(val) > 1e-4:
                        print(f"| {key} | {val:.4f} |")
                     else:
                        print(f"| {key} | {val} |")
                elif isinstance(val, bool):
                    print(f"| {key} | {'Yes' if val else 'No'} |")
                else:
                    # Truncate long strings/lists
                    s_val = str(val)
                    if len(s_val) > 50:
                        s_val = s_val[:47] + "..."
                    print(f"| {key} | {s_val} |")
                    
        # Mention other keys
        other_keys = [k for k in collected_metrics.keys() if k not in important_keys]
        if other_keys:
            print(f"\n**其他收集到的指标**: {', '.join(other_keys)}")

        os.chdir(cwd)
        register_path(self, kwargs, 'outputs_dir', rel_metrics)

    def inputShow(self, **kwargs):
        return f"开始按照用户需求收集ABACUS计算结果，任务输入参数为{kwargs['args']}。"
        
    def outputShow(self, kwargs):
        files = []
        tool_data = kwargs.get('tool_data', {})
        if tool_data.get('data_summary_file') and os.path.exists(tool_data.get('data_summary_file')):
            files.append(tool_data.get('data_summary_file'))
        return f"{kwargs['stdout']}", files
    
    def summary(self, kwargs):
        report = "stdout: " + kwargs["stdout"] + "\n" + "stderr: " + kwargs["stderr"] + "\n"
        return f"ABACUS计算结果收集任务执行情况：{report}, 如果出现没正常收集的指标，则是该工具或相关计算工具暂不支持该性质提取。请你总结收集到的计算结果，提炼展示关键信息，提醒用户引用ABACUS相关文献，并询问用户是否还有其他计算任务需求。"
