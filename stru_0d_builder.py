import os
import json
from typing import List, Union
from adam_community.tool import Tool
from pathlib import Path
from ase.io import write
from ase.build import molecule
from ase.data.g2 import molecule_names as g2_names
from utils.stru_read import read_structure, get_structure_info, print_structure_info
from utils.path_registry import register_path


class stru_basic_g2_molecule(Tool, calltype="python"):
    """
    用于基于ASE的G2分子结构数据库构建简单分子结构的L2工具。注意：在构建表面吸附结构时，无需额外调用该工具。
    
    Args:
        chem_formula (str): 必需。分子的化学式，该化学式必需在可选项内。可选项包括：'LiH', 'BeH', 'CH', 'CH2_s3B1d', 'CH2_s1A1d', 'CH3', 'CH4', 'NH', 'NH2', 'NH3', 'OH', 'H2O', 'HF', 'SiH2_s1A1d', 'SiH2_s3B1d', 'SiH3', 'SiH4', 'PH2', 'PH3', 'SH2', 'HCl', 'Li2', 'LiF', 'C2H2', 'C2H4', 'C2H6', 'CN', 'HCN', 'CO', 'HCO', 'H2CO', 'CH3OH', 'N2', 'N2H4', 'NO', 'O2', 'H2O2', 'F2', 'CO2', 'Na2', 'Si2', 'P2', 'S2', 'Cl2', 'NaCl', 'SiO', 'CS', 'SO', 'ClO', 'ClF', 'Si2H6', 'CH3Cl', 'CH3SH', 'HOCl', 'SO2', 'BF3', 'BCl3', 'AlF3', 'AlCl3', 'CF4', 'CCl4', 'OCS', 'CS2', 'COF2', 'SiF4', 'SiCl4', 'N2O', 'ClNO', 'NF3', 'PF3', 'O3', 'F2O', 'ClF3', 'C2F4', 'C2Cl4', 'CF3CN', 'C3H4_C3v', 'C3H4_D2d', 'C3H4_C2v', 'C3H6_Cs', 'C3H6_D3h', 'C3H8', 'butadiene', '2-butyne', 'methylenecyclopropane', 'bicyclobutane', 'cyclobutene', 'cyclobutane', 'isobutene', 'trans-butane', 'isobutane', 'C5H8', 'C6H6', 'H2CF2', 'HCF3', 'H2CCl2', 'HCCl3', 'H3CNH2', 'CH3CN', 'CH3NO2', 'CH3ONO', 'CH3SiH3', 'HCOOH', 'HCOOCH3', 'CH3CONH2', 'CH2NHCH2', 'NCCN', 'C2H6NH', 'CH3CH2NH2', 'H2CCO', 'CH2OCH2', 'CH3CHO', 'OCHCHO', 'CH3CH2OH', 'CH3OCH3', 'CH2SCH2', 'C2H6SO', 'CH3CH2SH', 'CH3SCH3', 'H2CCHF', 'CH3CH2Cl', 'H2CCHCl', 'H2CCHCN', 'CH3COCH3', 'CH3COOH', 'CH3COF', 'CH3COCl', 'C3H7Cl', 'C2H6CHOH', 'CH3CH2OCH3', 'C3H9N', 'C4H4O', 'C4H4S', 'C4H4NH', 'C5H5N', 'H2', 'SH', 'CCH', 'C2H3', 'CH3CO', 'H2COH', 'CH3O', 'CH3CH2O', 'CH3S', 'C2H5', 'C3H7', 'C3H9C', 'NO2'
        note (str): 必需。由AI命名的任务备注，用于标识本次执行的具体任务点（例如 "CO_molecule"）。
        output_file: (str): 必需。分子模型文件存储路径，支持多种格式，如.cif、.vasp(POSCAR)、.stru(STRU)等。
    """
    DISPLAY_NAME = "分子结构构建工具"
    CONDA_ENV = 'abacus-env'
    NETWORK = False
    collection_name = "ASE"
    PARTITION = "cpu"
    SIF = "abacus:1.0.5"
    LEVEL = 1

    def call(self, kwargs):
        cwd = os.getcwd()
        
        
        chem_formula = kwargs['args'].get('chem_formula')
        output_file = kwargs['args'].get('output_file')
        
        kwargs['tool_data'] = {'mole_path': None}
        try:
            allowed_chem_formula = list(g2_names)
        except Exception:
            allowed_chem_formula = ['LiH', 'BeH', 'CH', 'CH2_s3B1d', 'CH2_s1A1d', 'CH3', 'CH4', 'NH', 'NH2', 'NH3', 'OH', 'H2O', 'HF', 'SiH2_s1A1d', 'SiH2_s3B1d', 'SiH3', 'SiH4', 'PH2', 'PH3', 'SH2', 'HCl', 'Li2', 'LiF', 'C2H2', 'C2H4', 'C2H6', 'CN', 'HCN', 'CO', 'HCO', 'H2CO', 'CH3OH', 'N2', 'N2H4', 'NO', 'O2', 'H2O2', 'F2', 'CO2', 'Na2', 'Si2', 'P2', 'S2', 'Cl2', 'NaCl', 'SiO', 'CS', 'SO', 'ClO', 'ClF', 'Si2H6', 'CH3Cl', 'CH3SH', 'HOCl', 'SO2', 'BF3', 'BCl3', 'AlF3', 'AlCl3', 'CF4', 'CCl4', 'OCS', 'CS2', 'COF2', 'SiF4', 'SiCl4', 'N2O', 'ClNO', 'NF3', 'PF3', 'O3', 'F2O', 'ClF3', 'C2F4', 'C2Cl4', 'CF3CN', 'C3H4_C3v', 'C3H4_D2d', 'C3H4_C2v', 'C3H6_Cs', 'C3H6_D3h', 'C3H8', 'butadiene', '2-butyne', 'methylenecyclopropane', 'bicyclobutane', 'cyclobutene', 'cyclobutane', 'isobutene', 'trans-butane', 'isobutane', 'C5H8', 'C6H6', 'H2CF2', 'HCF3', 'H2CCl2', 'HCCl3', 'H3CNH2', 'CH3CN', 'CH3NO2', 'CH3ONO', 'CH3SiH3', 'HCOOH', 'HCOOCH3', 'CH3CONH2', 'CH2NHCH2', 'NCCN', 'C2H6NH', 'CH3CH2NH2', 'H2CCO', 'CH2OCH2', 'CH3CHO', 'OCHCHO', 'CH3CH2OH', 'CH3OCH3', 'CH2SCH2', 'C2H6SO', 'CH3CH2SH', 'CH3SCH3', 'H2CCHF', 'CH3CH2Cl', 'H2CCHCl', 'H2CCHCN', 'CH3COCH3', 'CH3COOH', 'CH3COF', 'CH3COCl', 'C3H7Cl', 'C2H6CHOH', 'CH3CH2OCH3', 'C3H9N', 'C4H4O', 'C4H4S', 'C4H4NH', 'C5H5N', 'H2', 'SH', 'CCH', 'C2H3', 'CH3CO', 'H2COH', 'CH3O', 'CH3CH2O', 'CH3S', 'C2H5', 'C3H7', 'C3H9C', 'NO2']
        if chem_formula not in allowed_chem_formula:
            raise ValueError(f"不支持的化学式: {chem_formula}。可用分子列表: {allowed_chem_formula}")
        # build molecule default in a box with vacuum 6 Angstrom
        try:
            atoms = molecule(chem_formula, vacuum=6)
        except Exception as e:
            raise RuntimeError(f"分子结构构建因以下原因失败: {str(e)}") from e
        try:
            write(output_file, atoms)
            mole_path_name = str(Path(output_file).name)
            rel_output = os.path.relpath(output_file, cwd)
            print(f"分子结构构建完成！构建的分子结构模型文件被保存为: {mole_path_name}")

            # 打印新结构信息
            stru_info = get_structure_info(atoms)
            print_structure_info(stru_info)

            kwargs['tool_data'] = {'mole_path': rel_output}
            os.chdir(cwd)
            
            # 使用简化的路径登记接口
            register_path(self, kwargs, 'outputs_dir', rel_output)
            
        except Exception as e:
            raise RuntimeError(f"分子结构保存失败，错误原因: {str(e)}") from e

    def inputShow(self, **kwargs):
        return f"根据用户需求构建分子结构，任务输入参数为{kwargs['args']}。注意，本工具只支持特定一些分子的构建，如果用户尝试构建本工具不支持的分子，会提示错误。同时，为了开展基于ABACUS的第一性原理计算，分子结构会被构建在一个超胞之中。"

    def outputShow(self, kwargs):
        files = []
        tool_data = kwargs.get('tool_data', {})
        mole_path = tool_data.get('mole_path')
        if mole_path and os.path.exists(mole_path):
            files.append(mole_path)
        return f"{kwargs['stdout']}", files

    def summary(self, kwargs):
        report = "stdout: " + kwargs["stdout"] + "\n" + "stderr: " + kwargs["stderr"] + "\n"
        return f"分子结构构建结果：{report}。请你总结任务完成情况，提炼展示关键信息，并与用户进行对话沟通下一步细节！"
