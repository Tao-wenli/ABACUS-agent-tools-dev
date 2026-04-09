from adam_community.tool import Tool
import os
import glob
import json
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Literal
from utils.env_setting import setting_abacus_calc_env
from utils.path_registry import register_path

class abacus_worker_elastic(Tool, calltype="python"):
    """
    用于执行ABACUS弹性常量计算的L2工具，该工具可从准备好的ABACUS计算任务输入出发，开展完整的ABACUS弹性常量计算任务。注意，用于计算弹性常量的结构必须是结构优化后的结构。
    
    该工具通过调用ABACUS-agent-tools的弹性常量计算工具完成弹性常量计算任务，完成如下步骤：
    - 1.检查ABACUS输入文件有效性并准备计算环境
    - 2.对初始结构进行自洽计算(SCF)获取应力
    - 3.根据设定的正应变(norm_strain)和剪切应变(shear_strain)生成形变结构
    - 4.对每个形变结构进行自洽计算(SCF)获取应力
    - 5.使用Pymatgen的ElasticTensor.from_independent_strains方法，基于应变-应力关系计算弹性常量
    - 6.计算并返回弹性张量、体积模量、剪切模量、杨氏模量和泊松比等关键指标
    
    Args:
        abacus_inputs_dir (str) : [PATH_REQUIRED] 必需。 ABACUS计算任务目录，其中至少需要包含ABACUS的输入文件INPUT, STRU, KPT，以及赝势和轨道文件，这些文件通过ABACUS输入文件生成器准备好。
        note (str): 必需。由AI命名的任务备注，用于标识本次执行的具体任务点（例如 "Fe_elastic"）。
        norm_strain (float, optional) : 可选。法向应变值，默认值为0.01。
        shear_strain (float, optional) : 可选。剪切应变值，默认值为0.01。
        kspacing (float, optional) : 可选。K点间距，用于弹性常量求解的ABACUS计算，默认值为0.14。单位为Bohr^{-1}。对于包括半导体(GaN, GaAs, Si等）在内的多数体系，普通任务的kspacing (0.14) 是足够的，对于金属体系（如Al, Fe），这一kspacing一般需要更小的值，比如0.08。如果用户有指定kspacing，则采用用户指定值。
        n_cpu (int, optional): 可选，默认值为6；当设置了n_gpu时，建议设为n_gpu*6。
        n_gpu (Literal[0,1], optional): 可选，GPU卡数，默认值为1；0表示CPU模式。除非用户要求，不开启多卡并行
        mpi_mode (Literal[0, 1], optional): 可选，MPI并行开关，默认值为1。1启用MPI并行，0仅OpenMP并行。
        
    Raises:
        FileNotFoundError: 如果ABACUS计算任务目录不存在，或者目录下没有必要的文件（如INPUT, STRU, KPT等）。
        RuntimeError: 如果ABACUS计算任务执行失败或返回错误。
    """
    DISPLAY_NAME = "ABACUS弹性常量计算工具"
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
            from abacusagent.modules.submodules.elastic import abacus_cal_elastic
        except ImportError as e:
            raise ImportError("Cannot properly import modules from abacus-agent-tools, please check !") from e
        
        cwd = os.getcwd()
        

        # 初始化参数
        abacus_inputs_dir = kwargs["args"].get("abacus_inputs_dir")
        norm_strain = kwargs["args"].get("norm_strain", 0.01)
        shear_strain = kwargs["args"].get("shear_strain", 0.01)
        kspacing = kwargs["args"].get("kspacing", 0.14)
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
        
        abacus_cal_elastic_results = abacus_cal_elastic(
            abacus_inputs_dir = abacus_inputs_dir_used,
            norm_strain = norm_strain,
            shear_strain = shear_strain,
            kspacing = kspacing
        )

        if not isinstance(abacus_cal_elastic_results, dict):
            raise RuntimeError("弹性常量计算返回结果格式不合法")
        if abacus_cal_elastic_results.get("message"):
            raise RuntimeError(str(abacus_cal_elastic_results["message"]))

        elastic_cal_dir = abacus_cal_elastic_results.get("elastic_cal_dir")
        elastic_tensor = abacus_cal_elastic_results.get("elastic_tensor")
        bulk_modulus = abacus_cal_elastic_results.get("bulk_modulus")
        shear_modulus = abacus_cal_elastic_results.get("shear_modulus")
        young_modulus = abacus_cal_elastic_results.get("young_modulus")
        poisson_ratio = abacus_cal_elastic_results.get("poisson_ratio")

        rel_elastic_cal_dir = os.path.relpath(str(elastic_cal_dir), cwd) if elastic_cal_dir else None
        kwargs['tool_data'] = {
            'elastic_cal_dir': rel_elastic_cal_dir
        }

        print("\n### ABACUS 弹性常数计算报告\n")
        print(f"**工作目录**: {rel_elastic_cal_dir}")
        
        print("#### 弹性模量")
        print("\n| 属性 | 数值 | 单位 |")
        print("| :--- | :--- | :--- |")
        print(f"| 体模量 | {bulk_modulus} | GPa |")
        print(f"| 剪切模量 | {shear_modulus} | GPa |")
        print(f"| 杨氏模量 | {young_modulus} | GPa |")
        print(f"| 泊松比 | {poisson_ratio} | - |\n")
        
        print("\n#### 弹性张量 (GPa)\n")
        # Format the tensor for better readability
        if isinstance(elastic_tensor, list):
            tensor_str = str(np.array(elastic_tensor))
            print(f"{tensor_str}")
        else:
            print(f"{elastic_tensor}\n")


        if elastic_cal_dir:
            os.chdir(cwd)
            register_path(self, kwargs, 'work_dir', os.path.relpath(str(elastic_cal_dir), cwd))
        
        
    def inputShow(self, **kwargs):
        return f"开展ABACUS弹性常量计算任务，任务输入参数为{kwargs['args']}，请注意，K点间距在弹性常量计算中会被单独设置，一般需要更小的值。该任务计算需要一定时间，用户可以新开一个对话窗口执行其他任务。"
    
    def outputShow(self, kwargs):
        files = []
        tool_data = kwargs.get('tool_data', {})
        # 目前弹性计算工具没有特定的输出文件需要展示，如果有可以添加在这里
        return f"{kwargs['stdout']}", files
    
    def summary(self, kwargs):
        report = "stdout: " + kwargs["stdout"] + "\n" + "stderr: " + kwargs["stderr"] + "\n"
        return f"ABACUS弹性常量计算任务执行情况：{report}，请你总结任务完成情况，提炼展示关键信息，提醒用户查看弹性常量计算结果，完成对ABACUS的引用，并询问用户是否还有其他计算任务需求。"
    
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
