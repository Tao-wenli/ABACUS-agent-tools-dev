from adam_community.tool import Tool
import os
import glob
from pathlib import Path
from typing import Dict, Any, List, Literal
from utils.md_analysis import calculate_rdf
from utils.path_registry import register_path

class abacus_basic_rdf_calculator(Tool, calltype="python"):
    """ABACUS 径向分布函数(RDF)计算 L1 工具，用于从 MD 轨迹文件中计算径向分布函数。
    
    Args:
        traj_file (str) : [PATH_REQUIRED] 必需。 ASE轨迹文件的路径，通常由ABACUS分子动力学计算生成。
        note (str): 由AI命名的任务备注，用于标识本次执行的具体任务点（例如 "Fe_rdf"）。
        elements (List[Union[List[str], str]]) : 必需。要计算RDF的元素对列表，支持两种格式：
            - 嵌套列表格式：[["O", "H"], ["O", "O"]]同样表示计算氧-氢和氧-氧之间的RDF
            - 字符串格式：["O-H", "O-O"]表示计算氧-氢和氧-氧之间的RDF
        rmax (float) : 可选。RDF计算的最大距离，单位为埃(Å)，默认为6.0。
        nbins (int) : 可选。RDF直方图的bin数量，默认为100。
        start (int) : 可选。用于RDF计算的轨迹起始帧索引，默认为0。
        end (int) : 可选。用于RDF计算的轨迹结束帧索引，默认为-1，表示使用所有可用帧。
        stride (int) : 可选。轨迹帧的采样间隔，默认为1，表示使用每一帧。
        output_dir (str) : 可选。输出文件的目录，默认为当前目录。
        
    Raises:
        FileNotFoundError: 如果指定的轨迹文件不存在。
        ValueError: 如果elements参数格式不正确或计算过程中出现错误。
        RuntimeError: 如果RDF计算失败。
    """
    DISPLAY_NAME = "ABACUS 径向分布函数计算工具"
    CONDA_ENV = 'abacus-env'
    NETWORK = False
    collection_name = "ABACUS"
    PARTITION = "cpu"
    CPU = 1
    GPU = 0
    SIF = "abacus:1.0.5"
    LEVEL = 1
    
    def call(self, kwargs):
        # Note:该工具直接调用 utils.md_analysis 中的 calculate_rdf 函数，不依赖 abacus-agent-tools 库。
        cwd = os.getcwd()
        
        # 解析参数
        traj_file = kwargs["args"].get("traj_file")
        elements = kwargs["args"].get("elements")
        rmax = kwargs["args"].get("rmax", 6.0)
        nbins = kwargs["args"].get("nbins", 100)
        start = kwargs["args"].get("start", 0)
        end = kwargs["args"].get("end", -1)
        stride = kwargs["args"].get("stride", 1)
        output_dir = kwargs["args"].get("output_dir", ".")
        
        # 调用独立的RDF计算函数
        results, image_files = calculate_rdf(
            traj_file=traj_file,
            elements=elements,
            rmax=rmax,
            nbins=nbins,
            start=start,
            end=end,
            stride=stride,
            output_dir=output_dir
        )
        
        # 将图像路径保存到tool_data中
        if "tool_data" not in kwargs:
            kwargs["tool_data"] = {}
        kwargs["tool_data"]["image_files"] = [os.path.relpath(str(p), cwd) for p in image_files]
        
        # 获取处理的帧数和元素对
        frame_count = (end - start) // stride if end != -1 else "所有"
        
        print("\n### ABACUS 径向分布函数(RDF)计算报告\n")
        
        print("\n#### 计算概览\n")
        print("| 指标 | 数值 |")
        print("| :--- | :--- |")
        print(f"| 处理帧数 | {frame_count} |")
        print(f"| 元素对 | {', '.join(elements)} |")
        
        rel_out = os.path.relpath(str(output_dir), cwd)
        print(f"| 输出目录 | {rel_out} |\n")

        os.chdir(cwd)
        register_path(self, kwargs, 'outputs_dir', rel_out)


    def inputShow(self, **kwargs):
        return f"开始计算ABACUS分子动力学轨迹的径向分布函数，任务输入参数为{kwargs['args']}。"
    
    def outputShow(self, kwargs):
        files = []
        tool_data = kwargs.get('tool_data', {})
        image_files = tool_data.get("image_files", [])
        if image_files:
            for f in image_files:
                if os.path.exists(f):
                    files.append(f)
        return f"{kwargs['stdout']}", files
    
    def summary(self, kwargs):
        report = "stdout: " + kwargs["stdout"] + "\n" + "stderr: " + kwargs["stderr"] + "\n"
        return f"ABACUS径向分布函数计算任务执行情况：{report}，请你总结任务完成情况，提炼展示关键信息，并与用户进行对话沟通下一步细节！"
