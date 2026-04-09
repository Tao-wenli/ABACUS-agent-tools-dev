import os
import json
from typing import List, Union
from adam_community.tool import Tool
from pathlib import Path
from utils.path_registry import register_path
from utils.stru_operations import prim2conven, conven2prim, make_supercell, swap_crystal_lattice
from utils.stru_read import read_structure, get_structure_info, print_structure_info, transfer_associated_suggestion
from ase.io import write
from ase import Atom
import numpy as np
import random


def _load_structure_or_raise(structure_path: str):
    """
    结构修改工具统一读取入口（上层薄包装）：
    - 统一走底层 utils.stru_read.read_structure
    - 这里不做格式特定修复，所有规范化与解析策略交给底层
    """
    atoms, _ = read_structure(structure_path, check_info=False)
    if atoms is None:
        raise ValueError(f"无法读取结构文件: {structure_path}")
    return atoms


class stru_basic_prim2conv(Tool, calltype="python"):
    """
    将原胞（primitive cell）转换为传统晶胞（conventional cell）的L1工具。
    
    Args:
        input_file (str): [PATH_REQUIRED] 必需。 输入结构文件路径。
        note (str): 必需。由AI命名的任务备注，用于标识本次执行的具体任务点（例如 "Al_prim2conv"）。
        output_file (str): 必需。晶格模型文件存储路径。支持多种格式，如.cif、.vasp(POSCAR)、.stru(STRU)等。
        symprec (float, optional): 可选。对称性判断的精度参数，默认为1e-3。值越小，对称性判断越严格。
    """
    DISPLAY_NAME = "原胞转传统晶胞工具"
    CONDA_ENV = 'abacus-env'
    NETWORK = False
    collection_name = "ASE"
    PARTITION = "cpu"
    SIF = "abacus:1.0.5"
    LEVEL = 1
    
    def call(self, kwargs):
        cwd = os.getcwd()
        
        
        input_file = kwargs['args'].get('input_file')
        output_file = kwargs['args'].get('output_file')
        symprec = float(kwargs['args'].get('symprec', 1e-3))
        
        try:
            # 读取输入结构
            atoms = _load_structure_or_raise(input_file)
            
            # 转换为常规单元格
            conventional_atoms = prim2conven(atoms, symprec=symprec)
            
            # 保存结构
            write(output_file, conventional_atoms)
            
            # 获取文件名用于显示
            output_path_name = str(Path(output_file).name)
            rel_out = os.path.relpath(output_file, cwd)
            print(f"原胞已成功转换为常规单元格！转换后的结构被保存为：{output_path_name}")

            # 打印新结构信息
            stru_info = get_structure_info(conventional_atoms)
            print_structure_info(stru_info)
            
            # 保存输出文件路径
            kwargs['tool_data'] = {
                "output_path": rel_out
            }
            os.chdir(cwd)
            register_path(self, kwargs, 'outputs_dir', rel_out)
            
        except Exception as e:
            kwargs['tool_data'] = {
                "output_path": None
            }
            raise RuntimeError(f"结构转换因以下原因失败: {str(e)}") from e
    
    def inputShow(self, **kwargs):
        return f"准备将原胞结构转换为标准常规单元格，任务输入参数为{kwargs['args']}。"
    
    def outputShow(self, kwargs):
        files = []
        if kwargs['tool_data'].get('output_path') and os.path.exists(kwargs['tool_data'].get('output_path')):
            files.append(kwargs['tool_data'].get('output_path'))
        return f"{kwargs['stdout']}", files
    
    def summary(self, kwargs):
        report = "stdout: " + kwargs["stdout"] + "\n" + "stderr: " + kwargs["stderr"] + "\n"
        return f"原胞转晶胞任务情况：{report}。请你总结任务完成情况，提炼展示关键信息，并与用户进行对话沟通下一步细节！"


class stru_basic_conv2prim(Tool, calltype="python"):
    """
    将传统晶胞（conventional cell）转换为原胞（primitive cell）的L1工具。
    
    Args:
        input_file (str): [PATH_REQUIRED] 必需。 输入结构文件路径，支持多种格式如.cif, .vasp, .STRU等。
        note (str): 必需。由AI命名的任务备注，用于标识本次执行的具体任务点（例如 "Fe2O3_conv2prim"）。
        output_file (str): 必需。晶格模型文件存储路径。支持多种格式，如.cif、.vasp(POSCAR)、.stru(STRU)等。
        symprec (float, optional): 可选。对称性判断的精度参数，默认为1e-3。值越小，对称性判断越严格。
    """
    DISPLAY_NAME = "传统晶胞转原胞工具"
    CONDA_ENV = 'abacus-env'
    NETWORK = False
    collection_name = "ASE"
    PARTITION = "cpu"
    SIF = "abacus:1.0.5"
    LEVEL = 1
    
    def call(self, kwargs):
        cwd = os.getcwd()
        
        
        input_file = kwargs['args'].get('input_file')
        output_file = kwargs['args'].get('output_file')
        symprec = float(kwargs['args'].get('symprec', 1e-3))
        
        try:
            # 读取输入结构
            atoms = _load_structure_or_raise(input_file)
            
            # 转换为原胞
            primitive_atoms = conven2prim(atoms, symprec=symprec)
            
            # 保存结构
            write(output_file, primitive_atoms)
            
            # 获取文件名用于显示
            output_path_name = str(Path(output_file).name)
            rel_out = os.path.relpath(output_file, cwd)
            print(f"常规单元格已成功转换为原胞！转换后的结构被保存为：{output_path_name}")

            # 打印新结构信息
            stru_info = get_structure_info(primitive_atoms)
            print_structure_info(stru_info)
            
            # 保存输出文件路径
            kwargs['tool_data'] = {
                "output_path": rel_out
            }
            os.chdir(cwd)
            register_path(self, kwargs, 'outputs_dir', rel_out)
            
        except Exception as e:
            kwargs['tool_data'] = {
                "output_path": None
            }
            raise RuntimeError(f"结构转换因以下原因失败: {str(e)}") from e
    
    def inputShow(self, **kwargs):
        return f"准备将常规单元格结构转换为原胞，任务输入参数为{kwargs['args']}。"
    
    def outputShow(self, kwargs):
        files = []
        if kwargs['tool_data'].get('output_path') and os.path.exists(kwargs['tool_data'].get('output_path')):
            files.append(kwargs['tool_data'].get('output_path'))
        return f"{kwargs['stdout']}", files
    
    def summary(self, kwargs):
        report = "stdout: " + kwargs["stdout"] + "\n" + "stderr: " + kwargs["stderr"] + "\n"
        return f"晶胞转原胞任务情况：{report}。请你总结任务完成情况，提炼展示关键信息，并与用户进行对话沟通下一步细节！"
    
    
class stru_basic_supercell_maker(Tool, calltype="python"):
    """
    用于基于晶体结构文件构建超胞的L1工具。该工具的超胞扩建功能在很多建模工具中已经内置，只有用户明确需要针对特定结构构建超胞时才调用这一工具。
    
    Args:
        bulk_path (str): [PATH_REQUIRED] 必需。 晶体结构文件路径。
        supercell_matrix (List[int]): 可选。超胞矩阵，用于基于单胞扩胞构建超胞。默认为[1, 1, 1]，代表不扩胞。
        output_file (str): 必需。晶格模型文件存储路径。支持多种格式，如.cif、.vasp(POSCAR)、.stru(STRU)等。
        note (str): 必需。由AI命名的任务备注，用于标识本次执行的具体任务点（例如 "Fe2O3_supercell"）。
    """
    DISPLAY_NAME = "超胞构建工具"
    CONDA_ENV = 'abacus-env'
    NETWORK = False  # may be true is needed
    collection_name = "ASE"
    PARTITION = "cpu"
    SIF = "abacus:1.0.5"
    LEVEL = 1
    
    def call(self, kwargs):
        cwd = os.getcwd()
        
        
        bulk_path = kwargs['args'].get('bulk_path')
        supercell_matrix = kwargs['args'].get('supercell_matrix', [1, 1, 1])
        output_file = kwargs['args'].get('output_file')
        
        try:
            atoms = _load_structure_or_raise(bulk_path)
            atoms = make_supercell(atoms, supercell_matrix)
            write(output_file, atoms)
            supercell_path_name = str(Path(output_file).name)
            rel_out = os.path.relpath(output_file, cwd)
            print(f"超胞结构构建完成！构建好的超胞结构被保存为：{supercell_path_name}。")

            # 打印新结构信息
            stru_info = get_structure_info(atoms)
            print_structure_info(stru_info)

            kwargs['tool_data'] = {
                "supercell_path": rel_out
            }
            os.chdir(cwd)
            register_path(self, kwargs, 'outputs_dir', rel_out)
        except Exception as e:
            raise RuntimeError(f"超胞结构构建因以下原因失败: {str(e)}") from e
        
    def inputShow(self, **kwargs):
        return "根据用户需求，针对已有晶胞构建超胞结构。"
    
    def outputShow(self, kwargs):
        files = []
        tool_data = kwargs.get('tool_data', {})
        supercell_path = tool_data.get('supercell_path')
        if supercell_path and os.path.exists(supercell_path):
            files.append(supercell_path)
        return f"{kwargs['stdout']}", files
    
    def summary(self, kwargs):
        report = "stdout: " + kwargs["stdout"] + "\n" + "stderr: " + kwargs["stderr"] + "\n"
        return f"超胞结构构建结果：{report}。请你总结任务完成情况，提炼展示关键信息，并与用户进行对话沟通下一步细节！"


class stru_basic_crystal_lattice_swapper(Tool, calltype="python"):
    """
    用于从已有结构文件出发，交换结构的两个晶格向量(lattice vector)位置的L1工具。该工具可用于将晶格周期性结构中的两个晶格向量进行交换，用来将非真空层的长边方向转换为C轴方向，以加速ABACUS MPI并行计算。目前，结构识别工具(stru_worker_identifier)已内置自动晶格轴变换功能，通常情况下您不需要手动调用此工具，除非用户特别需求
    
    Args:
        structure_path (str): [PATH_REQUIRED] 必需。 已存在的晶体结构模型文件路径。
        note (str): 必需。由AI命名的任务备注，用于标识本次执行的具体任务点（例如 "Pt111-CO_swap"）。
        swap_indices (list[int]): 必需。包含两个整数的列表，用于指定要交换的晶格向量的索引。例如，[0, 1] 表示交换第一个(A轴)和第二个(B轴)晶格向量的位置。由于晶格向量只存在A,B,C三个方向，所以输入的整数只能是0,1,2中的其中一个。并且这两个整数不能相等。
        output_file (str): 必需。交换后的晶格模型文件存储路径。支持多种格式，如.cif、.vasp(POSCAR)、.stru(STRU)等。
    """
    DISPLAY_NAME = "晶格向量变换工具"
    CONDA_ENV = 'abacus-env'
    NETWORK = False
    collection_name = "ASE"
    PARTITION = "cpu"
    SIF = "abacus:1.0.5"
    LEVEL = 1

    def call(self, kwargs):
        cwd = os.getcwd()
        
        
        structure_path = kwargs['args'].get('structure_path')
        swap_indices = kwargs['args'].get('swap_indices')
        output_file = kwargs['args'].get('output_file')
        
        if not os.path.exists(structure_path):
            raise RuntimeError("输入的晶体结构文件不存在！请先通过晶体结构构建工具构建晶体结构。")
        if not isinstance(swap_indices, list) or len(swap_indices) != 2:
            raise ValueError("输入的晶格向量索引参数错误！请输入一个包含两个整数的列表，用于指定要交换的晶格向量的索引。")
        if not all(isinstance(index, int) and 0 <= index <= 2 for index in swap_indices):
            raise ValueError("输入的晶格向量索引参数错误！请输入一个包含两个整数的列表，用于指定要交换的晶格向量的索引。整数只能是0,1,2中的其中一个。")
        if swap_indices[0] == swap_indices[1]:
            raise ValueError("输入的晶格向量索引参数错误！请输入一个包含两个整数的列表，用于指定要交换的晶格向量的索引。这两个整数不能相等。")
        try:
            structure = _load_structure_or_raise(structure_path)
        except Exception as e:
            raise RuntimeError(f"读取晶体结构文件失败! 报错信息: {str(e)}") from e
        
        # swap the cell for lattice
        try:
            print(f"交换前晶格向量：{structure.get_cell()}")
            print(f"交换晶格向量索引：{swap_indices} (0:x, 1:y, 2:z)")
            new_structure = swap_crystal_lattice(structure, swap_indices)
            print(f"交换后晶格向量：{new_structure.get_cell()}")
        except Exception as e:
            raise RuntimeError(f"晶格向量变换失败! 报错信息: {str(e)}") from e
        
        # output
        try:
            write(output_file, new_structure)
        except Exception as e:
            raise RuntimeError(f"晶格向量变换后的结构模型写入文件失败: {str(e)}") from e
        else:
            # 传递建议参数文件
            transfer_associated_suggestion(structure_path, output_file)
            
            swapped_path_name = str(Path(output_file).name)
            rel_out = os.path.relpath(output_file, cwd)
            print(f"晶体结构晶格向量交换完毕！晶格变换后的结构模型文件被保存在： {swapped_path_name}")

            # 打印新结构信息
            stru_info = get_structure_info(new_structure)
            print_structure_info(stru_info)

            kwargs['tool_data'] = {'swapped_path': rel_out}
            os.chdir(cwd)
            register_path(self, kwargs, 'outputs_dir', rel_out)

    def inputShow(self, **kwargs):
        return f"准备根据用户需求交换晶体结构的两个晶格向量，并保存变换后的结构文件，任务输入参数为{kwargs['args']}。"

    def outputShow(self, kwargs):
        files = []
        if kwargs['tool_data'].get('swapped_path') and os.path.exists(kwargs['tool_data'].get('swapped_path')):
            files.append(kwargs['tool_data'].get('swapped_path'))
        return f"{kwargs['stdout']}", files

    def summary(self, kwargs):
        report = "stdout: " + kwargs["stdout"] + "\n" + "stderr: " + kwargs["stderr"] + "\n"
        return f"晶格向量变换情况：{report}。请你理解并告知用户晶格向量变换之后的表面真空层方向和一维结构原子延展方向，以开展后续的针对性输入参数设置。同时，请你总结任务完成情况，提炼展示关键信息，并与用户进行对话沟通下一步细节！"


class stru_basic_vacancy(Tool, calltype="python"):
    """
    用于在晶体结构中创建空位缺陷的L1工具。
    
    Args:
        structure_path (str): [PATH_REQUIRED] 必需。 输入结构文件路径。
        note (str): 必需。任务备注。
        output_file (str): 必需。输出结构文件路径。
        element (str): 必需。要移除的元素符号。
        num_vacancies (int, optional): 可选。要移除的原子数量，默认为1。
        position_indices (List[int], optional): 可选。指定要移除的原子索引列表（从0开始）。如果不指定，将随机选择。
    """
    DISPLAY_NAME = "空位缺陷构建工具"
    CONDA_ENV = 'abacus-env'
    NETWORK = False
    collection_name = "ASE"
    PARTITION = "cpu"
    SIF = "abacus:1.0.5"
    LEVEL = 1
    
    def call(self, kwargs):
        cwd = os.getcwd()
        
        
        structure_path = kwargs['args'].get('structure_path')
        output_file = kwargs['args'].get('output_file')
        element = kwargs['args'].get('element')
        num_vacancies = int(kwargs['args'].get('num_vacancies', 1))
        position_indices = kwargs['args'].get('position_indices')
        
        try:
            atoms = _load_structure_or_raise(structure_path)
            
            # 找出目标元素的所有索引
            element_indices = [i for i, atom in enumerate(atoms) if atom.symbol == element]
            
            if not element_indices:
                raise ValueError(f"结构中不存在元素 {element}！")
            
            indices_to_remove = []
            if position_indices:
                for idx in position_indices:
                    if idx not in element_indices:
                        raise ValueError(f"索引 {idx} 不是元素 {element} 的原子！")
                indices_to_remove = position_indices
            else:
                if num_vacancies > len(element_indices):
                    raise ValueError(f"请求移除 {num_vacancies} 个原子，但仅有 {len(element_indices)} 个 {element} 原子！")
                indices_to_remove = random.sample(element_indices, num_vacancies)
            
            # 降序排序以安全删除
            indices_to_remove.sort(reverse=True)
            for idx in indices_to_remove:
                del atoms[idx]
            
            write(output_file, atoms)
            rel_out = os.path.relpath(output_file, cwd)
            print(f"成功创建 {len(indices_to_remove)} 个 {element} 空位。保存至 {rel_out}")
            
            stru_info = get_structure_info(atoms)
            print_structure_info(stru_info)
            
            kwargs['tool_data'] = {"output_path": rel_out}
            os.chdir(cwd)
            register_path(self, kwargs, 'outputs_dir', rel_out)
            
        except Exception as e:
            raise RuntimeError(f"空位构建失败: {e}")

    def inputShow(self, **kwargs):
        return f"准备构建空位缺陷: {kwargs['args']}"
    
    def outputShow(self, kwargs):
        files = []
        tool_data = kwargs.get('tool_data', {})
        path = tool_data.get('output_path')
        if path and os.path.exists(path):
            files.append(path)
        return f"{kwargs['stdout']}", files

    def summary(self, kwargs):
        return f"空位构建完成。{kwargs['stdout']}"


class stru_basic_substitution(Tool, calltype="python"):
    """
    用于在晶体结构中创建替换掺杂缺陷的L1工具。
    
    Args:
        structure_path (str): [PATH_REQUIRED] 必需。 输入结构文件路径。
        note (str): 必需。任务备注。
        output_file (str): 必需。输出结构文件路径。
        element (str): 必需。被替换的原始元素符号。
        substitute_element (str): 必需。用于替换的新元素符号。
        num_substitutions (int, optional): 可选。替换数量，默认为1。
        position_indices (List[int], optional): 可选。指定要替换的原子索引列表。如果不指定，将随机选择。
    """
    DISPLAY_NAME = "替换掺杂构建工具"
    CONDA_ENV = 'abacus-env'
    NETWORK = False
    collection_name = "ASE"
    PARTITION = "cpu"
    SIF = "abacus:1.0.5"
    LEVEL = 1
    
    def call(self, kwargs):
        cwd = os.getcwd()
        
        
        structure_path = kwargs['args'].get('structure_path')
        output_file = kwargs['args'].get('output_file')
        element = kwargs['args'].get('element')
        substitute_element = kwargs['args'].get('substitute_element')
        num_substitutions = int(kwargs['args'].get('num_substitutions', 1))
        position_indices = kwargs['args'].get('position_indices')
        
        try:
            atoms = _load_structure_or_raise(structure_path)
            
            element_indices = [i for i, atom in enumerate(atoms) if atom.symbol == element]
            
            if not element_indices:
                raise ValueError(f"结构中不存在元素 {element}！")
            
            indices_to_replace = []
            if position_indices:
                for idx in position_indices:
                    if idx not in element_indices:
                        raise ValueError(f"索引 {idx} 不是元素 {element} 的原子！")
                indices_to_replace = position_indices
            else:
                if num_substitutions > len(element_indices):
                    raise ValueError(f"请求替换 {num_substitutions} 个原子，但仅有 {len(element_indices)} 个 {element} 原子！")
                indices_to_replace = random.sample(element_indices, num_substitutions)
            
            for idx in indices_to_replace:
                atoms[idx].symbol = substitute_element
            
            write(output_file, atoms)
            rel_out = os.path.relpath(output_file, cwd)
            print(f"成功将 {len(indices_to_replace)} 个 {element} 原子替换为 {substitute_element}。保存至 {rel_out}")
            
            stru_info = get_structure_info(atoms)
            print_structure_info(stru_info)
            
            kwargs['tool_data'] = {"output_path": rel_out}
            os.chdir(cwd)
            register_path(self, kwargs, 'outputs_dir', rel_out)
            
        except Exception as e:
            raise RuntimeError(f"替换掺杂失败: {e}")

    def inputShow(self, **kwargs):
        return f"准备构建替换掺杂: {kwargs['args']}"
    
    def outputShow(self, kwargs):
        files = []
        path = kwargs['tool_data'].get('output_path')
        if path and os.path.exists(path):
            files.append(path)
        return f"{kwargs['stdout']}", files

    def summary(self, kwargs):
        return f"替换掺杂完成。{kwargs['stdout']}"


class stru_basic_interstitial(Tool, calltype="python"):
    """
    用于在晶体结构中创建间隙掺杂缺陷的L1工具。
    
    Args:
        structure_path (str): [PATH_REQUIRED] 必需。 输入结构文件路径。
        note (str): 必需。任务备注。
        output_file (str): 必需。输出结构文件路径。
        element (str): 必需。间隙原子的元素符号。
        fractional_coordinates (List[float], optional): 可选。间隙原子的分数坐标 [x, y, z]。如果不指定，将在晶胞中心附近随机放置（仅限单个原子）。
        cartesian_coordinates (List[float], optional): 可选。间隙原子的笛卡尔坐标 [x, y, z]。若提供了分数坐标，则忽略此参数。
    """
    DISPLAY_NAME = "间隙掺杂构建工具"
    CONDA_ENV = 'abacus-env'
    NETWORK = False
    collection_name = "ASE"
    PARTITION = "cpu"
    SIF = "abacus:1.0.5"
    LEVEL = 1
    
    def call(self, kwargs):
        cwd = os.getcwd()
        
        
        structure_path = kwargs['args'].get('structure_path')
        output_file = kwargs['args'].get('output_file')
        element = kwargs['args'].get('element')
        frac_coords = kwargs['args'].get('fractional_coordinates')
        cart_coords = kwargs['args'].get('cartesian_coordinates')
        
        try:
            atoms = _load_structure_or_raise(structure_path)
            cell = atoms.get_cell()
            
            pos = None
            if frac_coords:
                if len(frac_coords) != 3:
                    raise ValueError("分数坐标必须是包含3个浮点数的列表")
                pos = np.dot(frac_coords, cell)
            elif cart_coords:
                if len(cart_coords) != 3:
                    raise ValueError("笛卡尔坐标必须是包含3个浮点数的列表")
                pos = np.array(cart_coords)
            else:
                # 默认策略：晶胞几何中心 + 微小扰动
                center = np.sum(cell, axis=0) / 2.0
                offset = np.random.uniform(-0.5, 0.5, 3) # 0.5 A 范围内的随机扰动
                pos = center + offset
                print(f"未指定坐标，自动放置在晶胞中心附近: {pos}")
            
            atoms.append(Atom(element, position=pos))
            
            write(output_file, atoms)
            rel_out = os.path.relpath(output_file, cwd)
            print(f"成功添加 1 个 {element} 间隙原子。保存至 {rel_out}")
            
            stru_info = get_structure_info(atoms)
            print_structure_info(stru_info)
            
            kwargs['tool_data'] = {"output_path": rel_out}
            os.chdir(cwd)
            register_path(self, kwargs, 'outputs_dir', rel_out)
            
        except Exception as e:
            raise RuntimeError(f"间隙掺杂失败: {e}")

    def inputShow(self, **kwargs):
        return f"准备构建间隙掺杂: {kwargs['args']}"
    
    def outputShow(self, kwargs):
        files = []
        path = kwargs['tool_data'].get('output_path')
        if path and os.path.exists(path):
            files.append(path)
        return f"{kwargs['stdout']}", files

    def summary(self, kwargs):
        return f"间隙掺杂完成。{kwargs['stdout']}"
