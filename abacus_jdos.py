from adam_community.tool import Tool
import os
import glob
import json
from pathlib import Path
from typing import Dict, Any
from utils.env_setting import setting_abacus_calc_env
from utils.path_registry import register_path

class abacus_basic_jdos(Tool, calltype="python"):
    """
    使用PyATB在ABACUS SCF输出电荷文件之后计算并绘制联合态密度(JDOS)的L1工具。该工具一般在能带/DOS计算完成之后调用，在其他情况下调用该工具之前，需要先进行out_chg为0的SCF计算，以确保电荷文件存在。

    Args:
        abacus_inputs_dir (str): [PATH_REQUIRED] 必需。 ABACUS计算任务输入目录，包含INPUT/STRU/KPT及赝势/轨道文件。
        note (str): 必需。由AI命名的任务备注，用于标识本次执行的具体任务点（例如 "Fe_jdos"）。
        n_cpu (int, optional): 可选，CPU数量，默认6。

    Raises:
        FileNotFoundError: 当输入目录不存在或缺少必要文件时。
        RuntimeError: 当SCF未正常结束或未收敛，或PYATB计算失败。
    """

    DISPLAY_NAME = "ABACUS JDOS 计算工具"
    CONDA_ENV = 'abacus-env'
    NETWORK = False
    collection_name = "ABACUS"
    PARTITION = "cpu"
    CPU = 6
    GPU = 0
    MEM_PER_CPU = 4000
    SIF = "abacus:1.0.5"
    LEVEL = 1

    def call(self, kwargs):
        try:
            from abacusagent.modules.submodules.jdos_pyatb import pyatb_calculate_jdos
        except ImportError as e:
            raise ImportError("Cannot properly import modules from abacus-agent-tools, please check !") from e

        try:
            from abacusagent.modules.submodules.jdos_pyatb import pyatb_calculate_jdos
        except ImportError as e:
            raise ImportError("Cannot properly import modules from abacus-agent-tools, please check !") from e

        cwd = os.getcwd()
        

        abacus_inputs_dir = kwargs['args'].get('abacus_inputs_dir')
        n_cpu = kwargs['args'].get('n_cpu', self.CPU)
        n_gpu = 0
        mpi_mode = kwargs['args'].get('mpi_mode', 1)

        setting_abacus_calc_env(n_cpu=n_cpu, n_gpu=n_gpu, mpi_mode=mpi_mode)

        abacus_inputs_dir_used = Path(abacus_inputs_dir).absolute()

        try:
            result = pyatb_calculate_jdos(abacus_inputs_dir_used)
        except Exception as e:
            raise RuntimeError(f"调用abacus-agent-tools进行JDOS计算失败：{e}")
        else:
            if 'jdos_fig_path' not in result:
                msg = result.get('message', '未知错误')
                raise RuntimeError(f"JDOS计算失败：{msg}")

            rel_fig = os.path.relpath(str(result['jdos_fig_path']), cwd)
            work_path = result.get('work_path', '')
            rel_work_path = os.path.relpath(str(work_path), cwd) if work_path else None
            kwargs['tool_data'] = {
                'jdos_fig_path': rel_fig,
                'work_path': rel_work_path
            }
            print(f"JDOS计算完成，结果图像：{Path(rel_fig).name}，工作路径：{rel_work_path}")
            if rel_work_path:
                os.chdir(cwd)
                register_path(self, kwargs, 'work_dir', rel_work_path)

    def inputShow(self, **kwargs):
        return f"开始基于ABACUS+PYATB的JDOS计算，任务输入参数为{kwargs['args']}。SCF收敛后生成并绘制JDOS图像。"

    def outputShow(self, kwargs):
        files = []
        tool_data = kwargs.get('tool_data', {})
        if tool_data.get('jdos_fig_path') and os.path.exists(tool_data.get('jdos_fig_path')):
            files.append(tool_data.get('jdos_fig_path'))
        return f"{kwargs['stdout']}", files

    def summary(self, kwargs):
        report = "stdout: " + kwargs["stdout"] + "\n" + "stderr: " + kwargs["stderr"] + "\n"
        return f"ABACUS JDOS 计算执行情况：{report}，请你总结任务完成情况，提炼展示关键信息，并与用户进行对话沟通下一步细节！"

    def resAlloc(self, kwargs):
        n_cpu = kwargs['args'].get('n_cpu', self.CPU)
        n_gpu = kwargs['args'].get('n_gpu', self.GPU)
        mem_per_cpu = kwargs['args'].get('mem_per_cpu', self.MEM_PER_CPU)
        partition = kwargs['args'].get('partition', self.PARTITION)
        kwargs['tip'] = f"Hardware: {n_cpu} CPU，{n_gpu} GPU, {mem_per_cpu} MB MEM each CPU。"
        return {"CPU": n_cpu, "MEM_PER_CPU": mem_per_cpu, "GPU": n_gpu, "PARTITION": partition}
