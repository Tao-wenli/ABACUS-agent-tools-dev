import os
import json
from typing import List, Union
from adam_community.tool import Tool
from pathlib import Path
import numpy as np
from pymatgen.core import Lattice, Structure
from ase.build import bulk
from ase.io import write
from ase.spacegroup import crystal
from ase import Atoms
from utils.stru_read import read_structure, get_structure_info, print_structure_info
from utils.stru_operations import make_supercell
from utils.path_registry import register_path

class stru_basic_simple_bulk(Tool, calltype="python"):
    """
    用于从头构建简单体相晶体结构的 L1 工具。【功能边界说明】本工具**仅支持**参数说明中的标准晶体类型和标准晶体示例。

    Args:
        chem_formula (str): 必需。晶体的化学式。
        note (str): 必需。任务备注。
        output_file (str): 必需。输出路径。
        crystal_structure (str): 必需。晶体类型，必须是以下支持的类型之一：
            - "fcc": 面心立方 (如 Cu, Al)
            - "bcc": 体心立方 (如 Fe, Na)
            - "sc": 简单立方 (如 Po)
            - "diamond": 金刚石结构 (如 Si, Ge)
            - "hcp": 六方密堆积 (如 Mg, Ti)
            - "zincblende": 闪锌矿结构 (如 ZnS, GaAs)
            - "rocksalt": 岩盐结构 (如 NaCl, MgO)
            - "cesiumchloride": 氯化铯结构 (如 CsCl)
            - "fluorite": 萤石结构 (如 CaF2)
            - "wurtzite": 纤锌矿结构 (如 ZnS, GaN)
            - "tetragonal": 简单四方 (仅限单原子基胞)
            - "orthorhombic": 简单正交 (仅限单原子基胞)
            - "rhombohedral": 简单菱方 (仅限单原子基胞)
        a (float): 必需。晶格常数 a (Å)。
        b (float, optional): 晶格常数 b。
        c (float, optional): 晶格常数 c。
        alpha (float, optional): 晶格角度 alpha (度)。仅当构建 rhombohedral 晶胞时必需。
        cubic (int, optional): 对于立方系结构，1=传统晶胞(Conventional)，0=原胞(Primitive)。默认1。
        orthorhombic (int, optional): 对于hcp，1=正交晶胞，0=六方原胞。默认0。
        supercell_matrix (list[int], optional): 超胞矩阵。
    """
    DISPLAY_NAME = "简单晶体结构构建工具"
    CONDA_ENV = 'abacus-env'
    NETWORK = False  # may be true is needed
    collection_name = "ASE"
    PARTITION = "cpu"
    SIF = "abacus:1.0.5"
    LEVEL = 1

    def call(self, kwargs):
        cwd = os.getcwd()
        
        
        chem_formula = kwargs['args'].get('chem_formula')
        crystal_structure = kwargs['args'].get('crystal_structure')
        cubic = kwargs['args'].get('cubic', 1)
        orthorhombic = kwargs['args'].get('orthorhombic', 0)
        supercell_matrix = kwargs['args'].get('supercell_matrix', [1, 1, 1])
        a = kwargs['args'].get('a')
        b = kwargs['args'].get('b', None)
        c = kwargs['args'].get('c', None)
        output_file = kwargs['args'].get('output_file')

        special_params = {}
        
        cubic = False if cubic == 0 else True
        orthorhombic = False if orthorhombic == 0 else True
        
        if crystal_structure == 'hcp' or crystal_structure == 'wurtzite':
            if c is not None:
                special_params['c'] = c
            if crystal_structure == 'hcp':
                special_params['orthorhombic'] = orthorhombic
        if crystal_structure in ['fcc', 'bcc', 'diamond', 'zincblende', 'rocksalt', 'cesiumchloride', 'fluorite']:
            special_params['cubic'] = cubic
        if crystal_structure == 'orthorhombic':
            # special_params['orthorhombic'] = orthorhombic
            if b is None or c is None:
                raise ValueError("构建正交晶胞时，需要提供晶胞参数b和c")
            special_params['b'] = b
            special_params['c'] = c
        if crystal_structure == 'tetragonal':
            if c is None:
                raise ValueError("构建四方晶胞时，需要提供晶胞参数c")
            special_params['c'] = c
        if crystal_structure == 'rhombohedral':
            alpha_angle = kwargs['args'].get('alpha')
            if alpha_angle is None:
                raise ValueError("构建菱方晶胞时，需要提供晶格角度alpha")
            special_params['alpha'] = alpha_angle

        try:
            atoms = bulk(chem_formula, 
                         crystal_structure, 
                         a=a, **special_params)
            if supercell_matrix != [1, 1, 1]:
                atoms = make_supercell(atoms, supercell_matrix)
        except Exception as e:
            raise RuntimeError(f"简单晶体结构构建因以下原因失败: {str(e)}。请你换用MP数据库查询工具获取结构") from e
        try:
            write(output_file, atoms)
            rel_output = os.path.relpath(output_file, cwd)
            print(f"晶体结构构建完成！构建好的晶体结构已保存至 {rel_output}")

            # 打印新结构信息
            stru_info = get_structure_info(atoms)
            print_structure_info(stru_info)

            kwargs['tool_data'] = {
                "bulk_path": rel_output
            }
            os.chdir(cwd)
            register_path(self, kwargs, 'outputs_dir', rel_output)
            
        except Exception as e:
            kwargs['tool_data'] = {
                "bulk_path": None
            }
            raise RuntimeError(f"结构文件写入因以下原因失败: {str(e)}") from e

    def inputShow(self, **kwargs):
        return f"准备根据用户需求构建体相的晶体结构，并保存结构文件，任务输入参数为{kwargs['args']}。注意，此工具只能按照用户需求构建较为简单的晶体结构。若发生报错，可能是因为这种结构构建方式尚不支持。请用户检查构建得到的是晶胞还是原胞，若不符合需求，可以让我进行原胞-晶胞之间的转换。"
    
    def outputShow(self, kwargs):
        files = []
        tool_data = kwargs.get('tool_data', {})
        bulk_path = tool_data.get('bulk_path')
        if bulk_path and os.path.exists(bulk_path):
            files.append(bulk_path)
        return f"{kwargs['stdout']}", files
    
    def summary(self, kwargs):
        report = "stdout: " + kwargs["stdout"] + "\n" + "stderr: " + kwargs["stderr"] + "\n"
        return f"晶体结构构建结果：{report}。请你总结任务完成情况，提炼展示关键信息，并与用户进行对话沟通下一步细节！"


class stru_basic_wyckoff_bulk(Tool, calltype="python"):
    """
    基于Wyckoff位置构建晶体结构的L1工具。此工具可通过完整的晶体学参数（晶格参数、空间群和精确的Wyckoff位置坐标）以及完整的化学元素信息来生成晶体结构。使用此工具时，需要提供所有必要的晶体学参数，包括晶格常数、晶格角度、空间群和不同类别元素的原子在Wyckoff位置的坐标。这些参数可以让用户提供。若用户未提供，请你要求用户提供，或根据你自己的知识或联网搜索补全。
    
    Args:
        note (str): 由AI命名的任务备注，用于标识本次执行的具体任务点（例如 "Al_wyckoff_bulk"）。
        output_file (str): 必需。输出结构文件的路径。支持多种格式，如.cif、.vasp(POSCAR)、.stru(STRU)等。
        a (float): 必需，晶格参数'a'，单位为埃(Å)，第一个晶格矢量的长度。
        b (float): 必需，晶格参数'b'，单位为埃(Å)，第二个晶格矢量的长度。
        c (float): 必需，晶格参数'c'，单位为埃(Å)，第三个晶格矢量的长度。
        alpha (float): 必需，晶格角度α，单位为度(°)，晶格矢量b和c之间的夹角。
        beta (float): 必需，晶格角度β，单位为度(°)，晶格矢量c和a之间的夹角。
        gamma (float): 必需，晶格角度γ，单位为度(°)，晶格矢量a和b之间的夹角。
        spacegroup (Union[str, int]): 必需，空间群规范，可以提供为：
            - 字符串：国际空间群符号(例如，'Fm-3m'、'P63/mmc'、'Pnma')
            - 或者是相应的整数，它们代表国际晶体学表中的空间群编号(1-230)
        wyckoff_positions (List[List[Union[str, List[float], str]]]): 必需，Wyckoff位置规范列表。其中的每个元素应包含：
            - 元素符号(str)：如'Si'、'O'、'Al'
            - 分数坐标(List[float])：单位晶胞中的[x, y, z]坐标(0-1范围)
            - Wyckoff位置标签(str)：如'4a'、'8c'、'24d'
            示例：[['Si', [0.0, 0.0, 0.0], '4a'], ['O', [0.25, 0.25, 0.25], '8c']]
        
    """
    DISPLAY_NAME = "基于Wyckoff位置的晶体结构构建工具"
    CONDA_ENV = 'abacus-env'
    NETWORK = False
    collection_name = "ASE"
    PARTITION = "cpu"
    SIF = "abacus:1.0.5"
    LEVEL = 1
    
    def call(self, kwargs):
        cwd = os.getcwd()
        
        
        a = kwargs['args'].get('a')
        b = kwargs['args'].get('b')
        c = kwargs['args'].get('c')
        alpha = kwargs['args'].get('alpha')
        beta = kwargs['args'].get('beta')
        gamma = kwargs['args'].get('gamma')
        spacegroup = kwargs['args'].get('spacegroup')
        wyckoff_positions = kwargs['args'].get('wyckoff_positions')
        output_file = kwargs['args'].get('output_file')
        
        try:
            lattice = Lattice.from_parameters(a=a, b=b, c=c, alpha=alpha, beta=beta, gamma=gamma)

            crys_stru = Structure.from_spacegroup(
                sg=spacegroup,
                lattice=lattice,
                species=[wyckoff_position[0] for wyckoff_position in wyckoff_positions],
                coords=[wyckoff_position[1] for wyckoff_position in wyckoff_positions],
                tol=0.001,
            )

            atoms = crys_stru.to_ase_atoms()
            write(output_file, atoms)
            rel_output = os.path.relpath(output_file, cwd)
            print(f'晶体结构已成功构建并保存至: {rel_output}')
            
            # 打印新结构信息
            stru_info = get_structure_info(atoms)
            print_structure_info(stru_info)

            kwargs['tool_data'] = {
                'structure_path': rel_output,
            }
            os.chdir(cwd)
            register_path(self, kwargs, 'outputs_dir', rel_output)
            
        except Exception as e:
            print(f'晶体结构构建失败: {str(e)}。请提供完整的输入参数，或换用其它工具。')
            kwargs['tool_data'] = {
                'structure_path': None,
            }
    
    def inputShow(self, **kwargs):
        return f"准备基于Wyckoff位置构建晶体结构，任务输入参数为{kwargs['args']}。"
    
    def outputShow(self, kwargs):
        files = []
        if kwargs['tool_data'].get('structure_path') and os.path.exists(kwargs['tool_data'].get('structure_path')):
            files.append(kwargs['tool_data'].get('structure_path'))
        return f"{kwargs['stdout']}", files
    
    def summary(self, kwargs):
        report = "stdout: " + kwargs["stdout"] + "\n" + "stderr: " + kwargs["stderr"] + "\n"
        return f"基于Wyckoff位置的晶体结构构建结果：{report}。请你总结任务完成情况，提炼展示关键信息，并与用户进行对话沟通下一步细节！"

class stru_basic_spacegroup_crystal(Tool, calltype="python"):
    """
    基于空间群构建晶体结构的L1工具。
    【功能边界说明】
    本工具适用于已知晓完整晶体学参数的情况。
    必须提供：
    1. 准确的空间群 (符号或编号)
    2. 准确的晶格常数 (a, b, c, alpha, beta, gamma)
    3. 准确的不对称单元原子坐标 (Basis Atoms)
    若仅知道材料名称或化学式（如 "构建 TiO2 金红石结构"），但无法提供上述具体参数，
    请**不要**使用本工具，而应使用 **Materials Project 数据库工具** 进行检索和下载。

    Args:
        chem_formula (str): 必需。化学式。
        output_file (str): 必需。输出路径。
        note (str): 必需。任务备注。
        spacegroup (Union[str, int]): 必需。空间群符号或编号。
        a (float): 必需。晶格常数 a。
        b (float, optional): 晶格常数 b。
        c (float, optional): 晶格常数 c。
        alpha (float, optional): 晶格角度 alpha。
        beta (float, optional): 晶格角度 beta。
        gamma (float, optional): 晶格角度 gamma。
        basis_atoms (List[List[Union[str, float]]]): 必需。基组原子列表（不对称单元）。
    """
    DISPLAY_NAME = "基于空间群的晶体构建工具"
    CONDA_ENV = 'abacus-env'
    NETWORK = False
    collection_name = "ASE"
    PARTITION = "cpu"
    SIF = "abacus:1.0.5"
    LEVEL = 1

    def call(self, kwargs):
        cwd = os.getcwd()
        
        
        args = kwargs['args']
        chem_formula = args.get('chem_formula')
        output_file = args.get('output_file')
        spacegroup = args.get('spacegroup')
        a = args.get('a')
        b = args.get('b', a)
        c = args.get('c', a)
        alpha = args.get('alpha', 90)
        beta = args.get('beta', 90)
        gamma = args.get('gamma', 90)
        basis_atoms = args.get('basis_atoms')
        
        if not all([chem_formula, output_file, spacegroup, a, basis_atoms]):
            raise ValueError("构建晶体需要 chem_formula, output_file, spacegroup, a, 和 basis_atoms 参数")
        
        symbols = [item[0] for item in basis_atoms]
        basis = [item[1:] for item in basis_atoms]
        
        try:
            atoms = crystal(
                symbols=symbols,
                basis=basis,
                spacegroup=spacegroup,
                cellpar=[a, b, c, alpha, beta, gamma]
            )
        except Exception as e:
            raise RuntimeError(f"基于空间群的晶体构建因以下原因失败: {str(e)}。建议尝试使用MP数据库查询工具(stru_worker_mp_searcher)获取结构。") from e
            
        try:
            write(output_file, atoms)
            stru_path_name = str(Path(output_file).name)
            rel_output = os.path.relpath(output_file, cwd)
            print(f"{chem_formula} 晶体结构构建完成！保存为：{stru_path_name}")

            stru_info = get_structure_info(atoms)
            print_structure_info(stru_info)

            kwargs['tool_data'] = {
                "structure_path": rel_output
            }
            os.chdir(cwd)
            register_path(self, kwargs, 'outputs_dir', rel_output)
        except Exception as e:
            raise RuntimeError(f"结构文件写入失败: {str(e)}")

    def inputShow(self, **kwargs):
        return f"准备基于空间群构建晶体结构 ({kwargs['args'].get('chem_formula')})，空间群: {kwargs['args'].get('spacegroup')}。"

    def outputShow(self, kwargs):
        files = []
        path = kwargs['tool_data'].get('structure_path')
        if path and os.path.exists(path):
            files.append(path)
        return f"{kwargs['stdout']}", files

    def summary(self, kwargs):
        report = "stdout: " + kwargs["stdout"] + "\n" + "stderr: " + kwargs["stderr"] + "\n"
        return f"晶体结构构建结果：{report}。请你总结任务完成情况，提炼展示关键信息，并与用户进行对话沟通下一步细节！"

