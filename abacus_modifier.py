from adam_community.tool import Tool

import io
import json
import os
import glob
from pathlib import Path
import numpy as np
from utils.path_registry import register_path
from utils.atom_selection import load_selected_atoms


class abacus_basic_inputs_modifier(Tool, calltype="python"):
    """
    用于修改ABACUS的输入设置文件INPUT的L1工具。该函数添加额外的输入参数以及删除不需要的输入参数，或者是在用户指定DFT+U功能时，添加并编辑DFT+U计算的相关参数。严禁连续调用该函数。
    
    Args:
        abacus_inputs_dir (str) : [PATH_REQUIRED] 必需。 ABACUS计算任务路径。其中存放有ABACUS的计算参数输入文件INPUT和结构文件STRU。
        dft_plus_u_settings (Dict[str, list[float]], optional)  : 可选。用于指定DFT+U参数的字典，默认值为None。仅在用户强调需要DFT+U功能时，添加这些DFT+U计算参数，否则一律为None。
            - Key: 元素种类（如：'Fe', 'Ni').
            - Value: 一个长度为1或2的列表
            - - 列表长度为2时，其形式为: [orbital, U]。其中，'orbital'为{'p', 'd', 'f'}中的一个，代表对哪类原子轨道加U; 'U'值为一个浮点数。
            - - 列表长度为1时，列表第一个元素值为Hubbard U值。U值所加的轨道将根据元素类别信息推断。
        extra_input (Dict[str, Any], optional) : 可选。ABACUS输入文件生成时所需的额外输入参数。默认值为空字典{}，若用户有其他参数无法满足的输入参数设置需求，你需要在通过该字典传入相关的参数。参数需要是ABACUS支持的输入参数，以下列出几个常见参数供你快速使用，关于输入参数的具体信息你可以访问ABACUS知识库。
            - dft_functional (str, optional): 泛函类型，默认为pbe。目前支持的泛函类型有'lda', 'pbe', 'scan', 'hse', 'pbe0'以及LibXC库支持的所有泛函写法。
            - vdw_method (str, optional): 范德华较正类型，默认为None，即不使用。如果用户强调使用，请让用户在'd3_0'和'd3_bj'中选择，默认选择'd3_0'。
            - out_chg (int, optional): 电荷文件输出参数，设置为-1为不输出，0为输出二进制电荷，1为输出二进制电荷和Cube格式电荷。
            - init_chg (str, optional): ABACUS计算电荷初始化方法，可以是'atomic', 'random', 'file'和'auto'。一般不需要设置，仅当用户需要读取电荷文件时，设置'init_chg'。
            - force_thr_ev (float, optional): 结构优化的原子受力收敛阈值，单位为eV/Ang。
            - stress_thr (float, optional): 晶格结构优化的结构应力收敛阈值，单位为kbar。
            - mixing_beta (float, optional): ABACUS计算时的电荷密度混合参数，该值必须在(0,1)范围内取值，用于控制ABACUS的电子步收敛情况。如果用户的体系电子步（即SCF计算）收敛困难，可以适当调低该值到0.4, 0.2或0.1。
            - mixing_ndim (int, optional): ABACUS计算时的电荷密度混合维度，默认值为8。对于收敛困难体系，可调高该值到20，但会带来额外内存消耗。
            - smearing_method (str, optional): 电子步计算的展宽方法，可选值为"gauss", "fd", "mp", "mp2", "cold"和"fixed"。默认值为"gauss"。
            - smearing_sigma (float, optional): 电子步计算的展宽参数，单位为Ry。默认值为0.015。
            - gamma_only (int, optional): K点设置是否选择Gamma点，默认值为0。当K点设置选择Gamma点时，该值设置为1，同时，需去掉INPUT文件里的K点设置参数kspacing。也即：若用户想“使用GAMMA点计算”，则你须设置gamma_only为1, 并去掉kspacing参数。
        remove_input (list[str], optional)  : 可选，额外的用于删除INPUT文件内参数的列表，列表包括所有需要从INPUT文件中删除的参数名，默认值为[]。

    Raises:
        FileNotFoundError: 如果ABACUS计算任务路径`abacus_inputs_dir`中不存在INPUT文件。
        RuntimeError: 如果在修改输入文件INPUT时出错。
    """
    DISPLAY_NAME = "ABACUS INPUT修改工具"
    CONDA_ENV = 'abacus-env'
    NETWORK = False
    collection_name = "ABACUS"
    PARTITION = "cpu"
    SIF = "abacus:1.0.5"
    LEVEL = 1
    
    def call(self, kwargs):
        try:
            from abacusagent.modules.submodules.abacus import abacus_modify_input
        except ImportError as e:
            raise ImportError("Cannot properly import modules from abacus-agent-tools, please check !") from e
        
        print("任务母目录：" + os.getcwd())
        abacus_inputs_dir = kwargs['args'].get('abacus_inputs_dir')
        dft_plus_u_settings = kwargs['args'].get('dft_plus_u_settings', None)
        extra_input = kwargs['args'].get('extra_input', {})
        remove_input = kwargs['args'].get('remove_input', [])
        
        # dft_functional setting for hse and pbe0
        if extra_input.get('dft_functional') in ['hse', 'pbe0']:
            for k, v in {'exx_separate_loop': 1, 'exx_hybrid_step': 100,
            'exx_ccp_rmesh_times': 1, 
            'exx_dm_threshold': 1e-3, 
            'exx_real_number': 1}.items():
                extra_input.setdefault(k, v)
                
        # deal with False input but not None
        if not dft_plus_u_settings:
            dft_plus_u_settings = None
        # transfer abacus_inputs_dir to absolute path
        abacus_inputs_dir_used = Path(abacus_inputs_dir).absolute()
        
        abacus_modify_input_results = abacus_modify_input(
            abacus_inputs_dir=abacus_inputs_dir_used,
            dft_plus_u_settings=dft_plus_u_settings,
            extra_input=extra_input,
            remove_input=remove_input)
        
        if not isinstance(abacus_modify_input_results, dict):
            raise RuntimeError("INPUT修改返回结果格式不合法")
        if abacus_modify_input_results.get("message"):
            raise RuntimeError(f"{abacus_modify_input_results['message']}")

        input_content = abacus_modify_input_results['input_content']
        # 将修改后的INPUT文件路径保存到tool_data
        modified_input_file = str(Path(abacus_inputs_dir_used) / 'INPUT')
        
        # 保存文件路径到tool_data
        rel_modified = os.path.relpath(str(modified_input_file), os.getcwd())
        kwargs['tool_data'] = {
            'modified_input_file': rel_modified
        }
        
        rel_task = os.path.relpath(str(abacus_inputs_dir_used), os.getcwd())
        
        print("\n### ABACUS 输入参数修改报告\n")
        print(f"**修改后的文件**: {rel_modified}")
        
        print("\n#### 修改后的内容预览\n")
        print(input_content)
        
    def inputShow(self, **kwargs):
        return f"正在根据用户需求修改ABACUS输入文件，任务输入参数为：{kwargs['args']}。"
        
    def outputShow(self, kwargs):
        files = []
        # 从tool_data中获取文件路径
        if 'tool_data' in kwargs:
            if 'modified_input_file' in kwargs['tool_data'] and kwargs['tool_data']['modified_input_file']:
                files.append(kwargs['tool_data']['modified_input_file'])
        
        if files:
            return f"{kwargs['stdout']}" , files
        else:
            return f"{kwargs['stdout']}" , []
    
    def summary(self, kwargs):
        report = "stdout: " + kwargs["stdout"] + "\n" + "stderr: " + kwargs["stderr"] + "\n"
        return f"ABACUS INPUT文件修改情况：{report}，请你将输入文件INPUT内容整理成清晰易读的markdown表格格式，表头包括参数，值，以及附加的参数含义说明。请你用户进行对话沟通下一步细节！"


# class abacus_basic_stru_modifier(Tool, calltype="python"):
#     """
#     用于修改ABACUS的结构文件STRU的L1工具，该工具可修改STRU文件中的如下信息：原子赝势，原子轨道，原子初始磁矩和原子初始速度。仅在存在明确需求时调用该工具。
    
#     Args:
#         abacus_inputs_dir (str): [PATH_REQUIRED] 必需。 ABACUS计算任务路径。其中存放有ABACUS的计算参数输入文件INPUT和结构文件STRU。
#         pp (Dict[str, str], optional) : 可选，包含元素类型名称及其对应赝势文件路径的字典。如果参数未提供，将保持原有STRU文件的赝势路径不变。默认值为None。
#         orb (Dict[str, str], optional) : 可选，包含元素类型名称及其对应数值轨道文件路径的字典。如果参数未提供，将保持原有STRU文件的数值轨道路径不变。默认值为None。
#         cell (List[List[float]], optional) : 可选，包含晶格参数的一个3*3的二维float列表。默认值为None，代表不修改晶格常数。
#         coord_change_type (Literal["scale", "original"], optional) : 可选，当修改晶格参数时，原子坐标的调整方式。可选值为`scale`和`original`，默认值为`scale`:
#             - `scale`：根据晶格参数的缩放比例调整原子的笛卡尔坐标，原子的分数坐标不变。适用于大多数情形。
#             - `original`：原子的笛卡尔坐标不变。适用于大晶胞中的分子/团簇等孤立体系。
#         initial_magmoms (List[float] | List[List[float]], optional) : 可选，原子的初始磁矩，默认值为None。支持如下设置：
#             - 对于collinear计算：一个包含natom个float元素的列表，每个元素代表一个原子的初始磁矩。
#             - 对于non-collinear计算，且磁矩格式为Cartesian components：一个包含natom个3元素列表的列表，每个子列表代表一个原子的初始磁矩的Cartesian components。
#             - 对于non-collinear计算，且磁矩格式为angles：一个包含natom个float元素的列表，每个元素代表一个原子的初始磁矩的角度。
#         angle1 (List[float], optional) : 可选，在non-collinear情况下，指定z轴与自旋方向的夹角，单位为角度。需提供包含natom个float元素的列表。
#         angle2 (List[float], optional) : 可选，在non-collinear情况下，指定x轴与投影在xy平面上的自旋方向夹角，单位为角度。需提供包含natom个float元素的列表。
    
#     Raises:
#         ValueError: 如果`abacus_inputs_dir/STRU`路径不正确或文件不存在、或者如果`initial_magmoms`、`angle1`或`angle2`的长度不等于原子数量、或者`fix_atoms_idx`和`movable_coords`的长度不相等、或者`movable_coords`不是一个3元素列表的列表、或者`movable_coords`的每个子列表不是3个bool元素。
#         KeyError: 如果用户提供了元素的赝势或轨道文件路径，但该元素在STRU文件中不存在。
        
#     """
#     DISPLAY_NAME = "ABACUS STRU修改工具"
#     CONDA_ENV = 'abacus-env'
#     NETWORK = False
#     collection_name = "ABACUS"
#     PARTITION = "cpu"
#     SIF = "abacus:1.0.5"
#     LEVEL = 1
    
#     def call(self, kwargs):
#         try:
#             from abacusagent.modules.submodules.abacus import abacus_modify_stru
#         except ImportError as e:
#             raise ImportError("Cannot properly import modules from abacus-agent-tools, please check !") from e
        
#         print("任务母目录：" + os.getcwd())
#         abacus_inputs_dir = kwargs['args'].get('abacus_inputs_dir')
#         pp = kwargs['args'].get('pp', None)
#         orb = kwargs['args'].get('orb', None)
#         fix_atoms_idx = kwargs['args'].get('fix_atoms_idx', None)
#         cell = kwargs['args'].get('cell', None)
#         coord_change_type = kwargs['args'].get('coord_change_type', 'scale')
#         movable_coords = kwargs['args'].get('movable_coords', None)
#         initial_magmoms = kwargs['args'].get('initial_magmoms', None)
#         angle1 = kwargs['args'].get('angle1', None)
#         angle2 = kwargs['args'].get('angle2', None)
       
#         # modify STRU file
#         # transfer abacus_inputs_dir to Path
#         abacus_inputs_dir_used = Path(abacus_inputs_dir).absolute()
#         abacus_modify_stru_results = abacus_modify_stru(
#             abacus_inputs_dir=abacus_inputs_dir_used,
#             pp=pp,
#             orb=orb,
#             fix_atoms_idx=fix_atoms_idx,
#             cell=cell,
#             coord_change_type=coord_change_type,
#             movable_coords=movable_coords,
#             initial_magmoms=initial_magmoms,
#             angle1=angle1,
#             angle2=angle2)
#         if not isinstance(abacus_modify_stru_results, dict):
#             raise RuntimeError("STRU修改返回结果格式不合法")
#         if abacus_modify_stru_results.get("message"):
#             raise RuntimeError(f"ABACUS结构文件STRU修改过程中出现错误：{abacus_modify_stru_results['message']}")
#         stru_content = abacus_modify_stru_results['stru_content']
#         modified_stru_file = str(Path(abacus_inputs_dir_used) / 'STRU')
#         rel_stru = os.path.relpath(str(modified_stru_file), os.getcwd())
#         rel_task = os.path.relpath(str(abacus_inputs_dir_used), os.getcwd())
#         kwargs['tool_data'] = {
#             'modified_stru_file': rel_stru
#         }
        
#         print("\n### ABACUS STRU 修改报告")
#         print(f"**计算输入目录**: {rel_task}")
#         print("\n**编辑后的 STRU 文件**:")
#         print(stru_content)
            
        
#     def inputShow(self, **kwargs):
#         return f"正在根据用户需求修改ABACUS计算任务的STRU结构文件，任务输入参数为{kwargs['args']}。"
        
#     def outputShow(self, kwargs):
#         files = []
#         # 从tool_data中获取文件路径
#         if 'tool_data' in kwargs:
#             if 'modified_stru_file' in kwargs['tool_data'] and kwargs['tool_data']['modified_stru_file']:
#                 files.append(kwargs['tool_data']['modified_stru_file'])
        
#         if files:
#             return f"{kwargs['stdout']}" , files
#         else:
#             return f"{kwargs['stdout']}" , []
    
#     def summary(self, kwargs):
#         report = "stdout: " + kwargs["stdout"] + "\n" + "stderr: " + kwargs["stderr"] + "\n"
#         return f"STRU文件修改情况：{report}，请你确认修改情况，提炼展示关键信息，并与用户进行对话沟通下一步细节！"
    
