import os
import json
from typing import List, Union
from adam_community.tool import Tool
from pathlib import Path
from ase.io import write
from ase.build import nanotube
from utils.stru_read import read_structure, get_structure_info, print_structure_info
from utils.path_registry import register_path


class stru_basic_carbon_nanotube(Tool, calltype="python"):
    """
    构建碳纳米管(Carbon Nanotube, CNT)结构的 L1 工具。
    该工具基于ASE的nanotube功能，通过指定手性指数(n, m)构建单壁碳纳米管。
    支持自定义管长、键长、元素类型及真空层厚度。

    Args:
        chem_formula (str): 必需。化学式/标识符，用于标识和日志记录，如 'CNT_6_0'。
        output_file (str): 必需。输出结构文件的路径。支持多种格式，如.cif、.vasp(POSCAR)、.stru(STRU)等。
        note (str): 必需。由AI命名的任务备注，用于标识本次执行的具体任务点。
        n (int): 必需。手性指数 n。
        m (int): 必需。手性指数 m。
        length (int, optional): 沿轴向的重复单元数 (长度)，默认1。
        bond (float, optional): 原子间键长 (Å)，默认1.42。
        symbol (str, optional): 元素符号，默认'C'。
        vacuum (float, optional): 真空层厚度 (Å)。若提供，将沿所有非周期方向添加真空层并居中。建议值 5.0，此时会一共添加 10 Å 的真空层。

    Raises:
        ValueError: 当参数缺失或类型不支持时抛出。
        RuntimeError: 构建失败时抛出。
    """
    DISPLAY_NAME = "碳纳米管构建工具"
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
        n = args.get('n')
        m = args.get('m')
        length = args.get('length', 1)
        bond = args.get('bond', 1.42)
        symbol = args.get('symbol', 'C')
        vacuum = args.get('vacuum')
        
        if not all([chem_formula, output_file, n is not None, m is not None]):
            raise ValueError("构建碳纳米管需要 chem_formula, output_file, n, 和 m 参数")
            
        try:
            # 这里的nanotube函数参数参考自 ase.build.nanotube
            atoms = nanotube(
                n=n, 
                m=m, 
                length=length, 
                bond=bond, 
                symbol=symbol, 
                vacuum=vacuum
            )
            
            # 强制设置三维周期性，以支持超胞计算 (特别是当指定了 vacuum 时)
            # ASE nanotube 默认可能返回非周期边界，但 ABACUS 需要完整的晶格信息
            atoms.set_pbc([True, True, True])
            
        except Exception as e:
            raise RuntimeError(f"碳纳米管构建失败: {e}")

        try:
            write(output_file, atoms)
            stru_path_name = str(Path(output_file).name)
            rel_output = os.path.relpath(output_file, cwd)
            print(f"{chem_formula} 碳纳米管结构构建完成！保存为：{stru_path_name}")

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
        n = kwargs['args'].get('n')
        m = kwargs['args'].get('m')
        return f"准备构建碳纳米管 ({kwargs['args'].get('chem_formula')})，手性指数 ({n}, {m})。"

    def outputShow(self, kwargs):
        files = []
        tool_data = kwargs.get('tool_data', {})
        path = tool_data.get('structure_path')
        if path and os.path.exists(path):
            files.append(path)
        return f"{kwargs['stdout']}", files

    def summary(self, kwargs):
        report = "stdout: " + kwargs["stdout"] + "\n" + "stderr: " + kwargs["stderr"] + "\n"
        return f"碳纳米管结构构建结果：{report}。请你总结任务完成情况，提炼展示关键信息，并与用户进行对话沟通下一步细节！"
    

class stru_basic_polymer(Tool, calltype="python"):
    """
    用于构建一维周期性聚合物链结构的 L1 工具。
    该工具基于ASE的Atoms对象，通过定义单体原子坐标和链方向的周期性矢量来构建聚合物。
    默认沿Z轴构建，并自动添加真空层以隔离相邻链。

    Args:
        chem_formula (str): 必需。化学式，用于标识和日志记录，如 'PE' (聚乙烯)。
        output_file (str): 必需。输出结构文件的路径。支持多种格式，如.cif、.vasp(POSCAR)、.stru(STRU)等。
        note (str): 必需。由AI命名的任务备注，用于标识本次执行的具体任务点。
        monomer_atoms (List[List[Union[str, float]]]): 必需。单体原子列表。每个元素为 [symbol, x, y, z] (笛卡尔坐标 Å)。例如 [['C', 0, 0, 0], ['H', 0, 0, 1.1]]。
        chain_vector (List[float] | float): 必需。链方向的周期性矢量。
            - 如果是浮点数，表示沿Z轴的周期长度 (Å)。
            - 如果是列表 [vx, vy, vz]，表示周期性矢量 (目前仅支持 [0, 0, z])。
        vacuum (float, optional): 垂直于链方向的真空层厚度 (Å)，默认10.0。

    Raises:
        ValueError: 当参数缺失或类型不支持时抛出。
        RuntimeError: 构建失败时抛出。
    """
    DISPLAY_NAME = "聚合物构建工具"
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
        monomer_atoms_list = args.get('monomer_atoms')
        chain_vector = args.get('chain_vector')
        vacuum = args.get('vacuum', 10.0)
        
        if not all([chem_formula, output_file, monomer_atoms_list, chain_vector]):
            raise ValueError("构建聚合物需要 chem_formula, output_file, monomer_atoms, 和 chain_vector 参数")
            
        symbols = [item[0] for item in monomer_atoms_list]
        positions = [item[1:] for item in monomer_atoms_list]
        
        try:
            atoms = Atoms(symbols=symbols, positions=positions)
            
            # 处理 chain_vector
            if isinstance(chain_vector, (float, int)):
                c = float(chain_vector)
                cell = [vacuum, vacuum, c]
                pbc = [True, True, True]
            elif isinstance(chain_vector, list) and len(chain_vector) == 3:
                c_vec = np.array(chain_vector)
                if c_vec[0] == 0 and c_vec[1] == 0:
                        cell = [vacuum, vacuum, c_vec[2]]
                        pbc = [True, True, True]
                else:
                        raise ValueError("当前仅支持沿 Z 轴构建聚合物 (chain_vector应为 [0, 0, z] 或 长度数值)")
            else:
                raise ValueError(f"不支持的 chain_vector 格式: {chain_vector}")
                
            atoms.set_cell(cell)
            atoms.set_pbc(pbc)
            atoms.center(axis=(0, 1)) # 在非周期方向居中
            
        except Exception as e:
            raise RuntimeError(f"聚合物构建失败: {e}")

        try:
            write(output_file, atoms)
            stru_path_name = str(Path(output_file).name)
            rel_output = os.path.relpath(output_file, cwd)
            print(f"{chem_formula} 聚合物结构构建完成！保存为：{stru_path_name}")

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
        return f"准备构建聚合物结构 ({kwargs['args'].get('chem_formula')})。"

    def outputShow(self, kwargs):
        files = []
        tool_data = kwargs.get('tool_data', {})
        path = tool_data.get('structure_path')
        if path and os.path.exists(path):
            files.append(path)
        return f"{kwargs['stdout']}", files

    def summary(self, kwargs):
        report = "stdout: " + kwargs["stdout"] + "\n" + "stderr: " + kwargs["stderr"] + "\n"
        return f"聚合物结构构建结果：{report}。请你总结任务完成情况，提炼展示关键信息，并与用户进行对话沟通下一步细节！"

