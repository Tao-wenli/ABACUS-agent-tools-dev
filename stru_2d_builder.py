import os
import json
from typing import List, Union
from adam_community.tool import Tool
from pathlib import Path
import numpy as np
from ase.io import write
from ase.build import surface, molecule, add_adsorbate
from ase.build import stack
from ase import Atoms, Atom
from ase.data.g2 import molecule_names as g2_names
from utils.stru_read import read_structure, get_structure_info, print_structure_info
from utils.stru_operations import make_supercell
from utils.path_registry import register_path
from utils.adsorption_kits import apply_default_orientation, get_adsorption_sites, sort_sites_by_center

class stru_worker_slab(Tool, calltype="python"):
    """
    用于从已有传统晶胞 (convential cell) 结构出发，构建晶体表面 (slab) 结构的L2工具。
    
    Args:
        bulk_path (str): [PATH_REQUIRED] 必需。 已存在的晶体结构模型文件路径。这个晶体结构来自于用户上传的文件，或者是通过其他工具获取的晶体结构。
        miller_index (list[int]): 必需。表面的米勒指数，一个长度为3的int数组，用于定义晶面的方向，如[1, 1, 1]。
        layers (int) : 必需。表面的层数，用于定义 slab 结构的厚度。一般可以取4及以上。
        vacuum (float) : 必需。表面真空层厚度，单位为Angstrom (埃, Å)。
        supercell_matrix (list[int], optional) : 可选。超胞尺寸，用于定义 slab 结构的二维周期重复性，默认值为[1, 1], 即不重复。一般来说，需要进行一定的扩胞(如[2, 2])，以确保表面结构的自由度和后续吸附分子的合理位置。
        output_file (str) : 必需。表面结构模型文件存储路径，支持多种格式，如.cif、.vasp(POSCAR)、.stru(STRU)等。
        note (str): 必需。由AI命名的任务备注，用于标识本次执行的具体任务点（例如 "Pt111_slab"）。
    """
    DISPLAY_NAME = "表面结构构建工具"
    CONDA_ENV = 'abacus-env'
    NETWORK = False
    collection_name = "ASE"
    PARTITION = "cpu"
    SIF = "abacus:1.0.5"
    LEVEL = 2

    def call(self, kwargs):
        cwd = os.getcwd()
        
        
        bulk_path = kwargs['args'].get('bulk_path')
        miller_index = kwargs['args'].get('miller_index')
        layers = kwargs['args'].get('layers')
        vacuum = kwargs['args'].get('vacuum')
        supercell_matrix = kwargs['args'].get('supercell_matrix', [1, 1])
        output_file = kwargs['args'].get('output_file')
        
        bulk_atoms, _ = read_structure(bulk_path)
        try:
            # vacuum need to be divided by 2 because the surface function will add vacuum to both sides
            slab = surface(bulk_atoms, miller_index, layers, vacuum/2)
            slab = make_supercell(slab, supercell_matrix + [1])
            
            # Explicitly set PBC to True for all directions (required for ABACUS)
            # ASE surface() sets pbc=[True, True, False] by default
            slab.pbc = [True, True, True]
            
        except Exception as e:
            raise RuntimeError(f"表面结构构建因以下原因失败: {str(e)}") from e
        try:
            write(output_file, slab)
        except Exception as e:
            raise RuntimeError(f"表面结构保存失败: {str(e)}") from e
        else:
            slab_path_name = str(Path(output_file).name)
            rel_output = os.path.relpath(output_file, cwd)
            print(f"表面结构构建完成！构建好的表面结构被保存为: {slab_path_name}") 

            # 打印新结构信息
            stru_info = get_structure_info(slab)
            print_structure_info(stru_info)

            kwargs['tool_data'] = {'slab_path': rel_output}
            os.chdir(cwd)
            register_path(self, kwargs, 'outputs_dir', rel_output)
        
    def inputShow(self, **kwargs):  
        return f"准备根据用户需求构建表面结构，并保存结构文件，任务输入参数为{kwargs['args']}。"
    
    def outputShow(self, kwargs):
        files = []
        if kwargs['tool_data'].get('slab_path') and os.path.exists(kwargs['tool_data'].get('slab_path')):
            files.append(kwargs['tool_data'].get('slab_path'))
        return f"{kwargs['stdout']}", files

    def summary(self, kwargs):
        report = "stdout: " + kwargs["stdout"] + "\n" + "stderr: " + kwargs["stderr"] + "\n"
        return f"表面结构构建结果：{report}，请你总结任务完成情况，提炼展示关键信息，并与用户进行对话沟通下一步细节！"  


class stru_worker_get_adsorption_sites(Tool, calltype="python"):
    """
    用于获取与分析给定表面结构中的潜在吸附位点（如ontop, bridge, hollow等）及其坐标的L2工具。
    该工具会将识别到的吸附位点信息保存为JSON文件，供后续建模使用。
    
    Args:
        slab_path (str): [PATH_REQUIRED] 必需。 表面结构文件路径。
        note (str): 必需。任务备注。
        center_only (Literal[0, 1], optional): 可选，是否只输出接近晶格中心的吸附位点。1为开启，0为关闭。默认值为1。
        max_sites (int, optional): 可选，每类吸附位点保留的最大数量（仅在center_only=1时生效）。默认值为3（即每类推荐最靠近中心的前3个位点）。
    """
    DISPLAY_NAME = "表面吸附位点获取工具"
    CONDA_ENV = 'abacus-env'
    NETWORK = False
    collection_name = "ASE"
    PARTITION = "cpu"
    SIF = "abacus:1.0.5"
    LEVEL = 2

    def call(self, kwargs):
        cwd = os.getcwd()
        
        
        slab_path = kwargs['args'].get('slab_path')
        center_only = int(kwargs['args'].get('center_only', 1))
        # 默认保留前3个位点，以供选择
        max_sites = int(kwargs['args'].get('max_sites', 3))

        slab, _ = read_structure(slab_path)
        
        try:
            sites = get_adsorption_sites(slab)
            
            # Filter and sort sites if center_only is enabled
            if center_only:
                sites = sort_sites_by_center(slab, sites, max_sites=max_sites)
            else:
                sites = sort_sites_by_center(slab, sites, max_sites=None)

            # Print sites nicely in Markdown
            print("\n### 识别到的吸附位点")
            if center_only:
                print(f"> 已启用中心筛选：每类仅显示靠近晶胞中心的前 {max_sites} 个位点")
            
            print("\n| 类型 | 排名 | 坐标 (x, y, z) | 距离中心(Å) |")
            print("| :--- | :---: | :--- | :---: |")
            
            site_summary = []
            sites_for_json = {}
            recommended_types = []
            
            for site_type, site_info_list in sites.items():
                sites_for_json[site_type] = []
                if site_info_list:
                    recommended_types.append(site_type)
                    
                for i, site_info in enumerate(site_info_list):
                    coord = site_info['coord']
                    dist = site_info['distance']
                    
                    # Keep 3 decimals
                    c_str = f"[{coord[0]:.3f}, {coord[1]:.3f}, {coord[2]:.3f}]"
                    print(f"| {site_type} | {i} | {c_str} | {dist:.3f} |")
                    
                    # Convert numpy array to list for JSON serialization
                    site_data = {
                        'type': site_type,
                        'rank': i,
                        'coordinate': coord.tolist(),
                        'distance_to_center': float(dist)
                    }
                    site_summary.append(site_data)
                    sites_for_json[site_type].append(site_data)
            
            # Save sites to JSON file
            slab_name = Path(slab_path).stem
            sites_file = f"{slab_name}_adsorption_sites.json"
            with open(sites_file, 'w') as f:
                json.dump(sites_for_json, f, indent=4)
            
            print(f"\n吸附位点信息已保存至: {sites_file}")
            print(f"推荐的位点类型: {', '.join(recommended_types)}")
            
            kwargs['tool_data'] = {
                'sites_file': sites_file
            }
            
            # Register output file
            os.chdir(cwd)
            register_path(self, kwargs, 'outputs_dir', sites_file)
            
        except Exception as e:
            raise RuntimeError(f"吸附位点分析失败: {str(e)}") from e

    def inputShow(self, **kwargs):
        return f"准备分析表面吸附位点: {kwargs['args']}."
    
    def outputShow(self, kwargs):
        files = []
        tool_data = kwargs.get('tool_data', {})
        sites_file = tool_data.get('sites_file')
        if sites_file and os.path.exists(sites_file):
            files.append(sites_file)
        return f"{kwargs['stdout']}", files

    def summary(self, kwargs):
        report = "stdout: " + kwargs["stdout"] + "\n" + "stderr: " + kwargs["stderr"] + "\n"
        return f"吸附位点分析完成。分析情况：{report}。请你总结任务完成情况，提炼展示关键信息，并与用户进行对话沟通下一步细节！"


class stru_worker_add_adsorbate(Tool, calltype="python"):
    """
    用于从已有表面结构文件和分子结构文件（或分子/原子片段的化学式）出发，将吸附质（原子，分子等）添加到表面吸附结构的L2工具。该工具进行表面上的吸附质放置操作，吸附质将自动被放置在表面中央，该工具支持将吸附质放置在表面上方任意高度。该工具默认表面真空层方向在Z轴方向，若目标结构真空层为非Z轴方向，需先调用晶格变换工具进行变换。
    
    Args:
        slab_path (str) : [PATH_REQUIRED] 必需。 已存在的表面结构模型文件路径。这一表面结构可由用户提供或通过已有工具构建。
        adsorbate (str): [PATH_REQUIRED] 必需。 吸附质结构输入，按判断优先级分别支持如下写法：
            1. 已存在的分子结构文件的路径。
            2. 存在于G2数据库中的分子的化学式。也即，**在构建表面吸附结构时，无需额外调用分子结构构建工具。**
            3. 单个原子的元素符号，此时这一字符串将在ASE中被自动转换为Atoms类型。例如 "H" 表示氢原子。
        note (str): 必需。由AI命名的任务备注，用于标识本次执行的具体任务点（例如 "Cu111_4L_CO"）。
        output_file (str) : 必需。表面吸附结构模型文件存储路径，支持多种格式，如.cif、.vasp(POSCAR)、.stru(STRU)等。
        height (float, optional) : 可选，默认为2.5。在真空层(z轴)方向上，吸附分子距离表面的高度，单位为Angstrom (埃, Å)。
        site_type (str, optional): 可选，默认为 'ontop'。指定吸附位点类型，如 'ontop', 'bridge', 'hollow', 'fcc', 'hcp' 等。工具会优先从关联的位点文件中读取该类型的位点，若文件不存在则自动识别。
        site_rank (int, optional): 可选，默认为 0。指定使用第几个推荐位点（按距离中心排序，0为最近）。
        adsorption_sites_path (str, optional): [PATH_REQUIRED] 可选。 默认为 None。显式指定吸附位点 JSON 文件的路径。如果不指定，工具将尝试在当前目录下寻找与 slab 文件同名的默认位点文件（如 "slab_name_adsorption_sites.json"）。
        adsorption_site (List[float], optional): 可选，默认为 None。直接指定吸附位点坐标列表 [x, y]。若指定此参数，将忽略 site_type, site_rank 和 adsorption_sites_path。除非用户特别需要，否则不建议直接指定位点坐标。
        rotations (Union[str, List[dict]], optional): 可选，默认为None。分子旋转操作。支持字符串格式 "axis=angle" (如 "x=90,z=45") 或列表格式 [{'axis': 'x', 'angle': 90}]。如果不指定，且 adsorption_site 被指定，工具将尝试应用分子的合理默认朝向（如CO垂直C端朝下，H2O垂直O端朝下，H2平行）。除非用户特别需要，否则不建议指定旋转操作。
        mol_index (int, optional): 可选。吸附分子的锚点原子索引。指定哪个原子位于吸附位点正上方。默认 None。不指定时，将尝试根据分子类型选择合理的锚点（如CO选C，H2O选O）。除非用户特别需要，否则不建议指定锚点索引。
    """
    DISPLAY_NAME = "表面吸附结构构建工具"
    CONDA_ENV = 'abacus-env'
    NETWORK = False
    collection_name = "ASE"
    PARTITION = "cpu"
    SIF = "abacus:1.0.5"
    LEVEL = 2

    def call(self, kwargs):
        cwd = os.getcwd()
        
        
        slab_path = kwargs['args'].get('slab_path')
        adsorbate = kwargs['args'].get('adsorbate')
        height = kwargs['args'].get('height', 2.5)
        output_file = kwargs['args'].get('output_file')
        
        # Site selection parameters
        adsorption_site = kwargs['args'].get('adsorption_site', None)
        adsorption_sites_path = kwargs['args'].get('adsorption_sites_path', None)
        site_type = kwargs['args'].get('site_type', 'ontop')
        site_rank = int(kwargs['args'].get('site_rank', 0))
        
        rotations = kwargs['args'].get('rotations', None)
        mol_index = kwargs['args'].get('mol_index', None) 
        
        try:
            allowed_chem_formula = list(g2_names)
        except Exception:
            allowed_chem_formula = ['LiH', 'BeH', 'CH', 'CH2_s3B1d', 'CH2_s1A1d', 'CH3', 'CH4', 'NH', 'NH2', 'NH3', 'OH', 'H2O', 'HF', 'SiH2_s1A1d', 'SiH2_s3B1d', 'SiH3', 'SiH4', 'PH2', 'PH3', 'SH2', 'HCl', 'Li2', 'LiF', 'C2H2', 'C2H4', 'C2H6', 'CN', 'HCN', 'CO', 'HCO', 'H2CO', 'CH3OH', 'N2', 'N2H4', 'NO', 'O2', 'H2O2', 'F2', 'CO2', 'Na2', 'Si2', 'P2', 'S2', 'Cl2', 'NaCl', 'SiO', 'CS', 'SO', 'ClO', 'ClF', 'Si2H6', 'CH3Cl', 'CH3SH', 'HOCl', 'SO2', 'BF3', 'BCl3', 'AlF3', 'AlCl3', 'CF4', 'CCl4', 'OCS', 'CS2', 'COF2', 'SiF4', 'SiCl4', 'N2O', 'ClNO', 'NF3', 'PF3', 'O3', 'F2O', 'ClF3', 'C2F4', 'C2Cl4', 'CF3CN', 'C3H4_C3v', 'C3H4_D2d', 'C3H4_C2v', 'C3H6_Cs', 'C3H6_D3h', 'C3H8', 'butadiene', '2-butyne', 'methylenecyclopropane', 'bicyclobutane', 'cyclobutene', 'cyclobutane', 'isobutene', 'trans-butane', 'isobutane', 'C5H8', 'C6H6', 'H2CF2', 'HCF3', 'H2CCl2', 'HCCl3', 'H3CNH2', 'CH3CN', 'CH3NO2', 'CH3ONO', 'CH3SiH3', 'HCOOH', 'HCOOCH3', 'CH3CONH2', 'CH2NHCH2', 'NCCN', 'C2H6NH', 'CH3CH2NH2', 'H2CCO', 'CH2OCH2', 'CH3CHO', 'OCHCHO', 'CH3CH2OH', 'CH3OCH3', 'CH2SCH2', 'C2H6SO', 'CH3CH2SH', 'CH3SCH3', 'H2CCHF', 'CH3CH2Cl', 'H2CCHCl', 'H2CCHCN', 'CH3COCH3', 'CH3COOH', 'CH3COF', 'CH3COCl', 'C3H7Cl', 'C2H6CHOH', 'CH3CH2OCH3', 'C3H9N', 'C4H4O', 'C4H4S', 'C4H4NH', 'C5H5N', 'H2', 'SH', 'CCH', 'C2H3', 'CH3CO', 'H2COH', 'CH3O', 'CH3CH2O', 'CH3S', 'C2H5', 'C3H7', 'C3H9C', 'NO2']
        
        slab, _ = read_structure(slab_path)
        
        # 处理吸附质结构
        adsorbate_formula = None
        try:
            if os.path.exists(adsorbate):
                try:
                    adsorbate_atoms, _ = read_structure(adsorbate)
                    adsorbate_formula = adsorbate_atoms.get_chemical_formula()
                except Exception as e:
                    raise RuntimeWarning(f"识别到吸附物结构文件，但是读取失败! 将尝试其他识别方式。警告信息：{str(e)}") from e
            
            # If not a file or file read failed, try as chemical formula
            if adsorbate_formula is None:
                if adsorbate in allowed_chem_formula:
                    adsorbate_atoms = molecule(adsorbate)
                    adsorbate_formula = adsorbate
                else:
                    # Try as simple atom or custom molecule string
                    try:
                        adsorbate_atoms = Atoms([Atom(adsorbate)])
                        adsorbate_formula = adsorbate
                    except Exception:
                         raise ValueError(f"无法识别吸附质 '{adsorbate}'。请提供有效的结构文件路径、G2数据库分子名或元素符号。")
        except Exception as e:
            raise RuntimeError(f"处理吸附质结构失败！报错信息: {str(e)}") from e
        
        # Apply defaults if rotations/mol_index not specified
        if rotations is None and mol_index is None:
            adsorbate_atoms, rec_mol_index = apply_default_orientation(adsorbate_atoms, adsorbate_formula)
            mol_index = rec_mol_index
        else:
            if mol_index is None:
                mol_index = 0

        # Apply user rotations
        if rotations:
            try:
                if isinstance(rotations, str):
                    for part in rotations.split(','):
                        if '=' in part:
                            axis, angle = part.split('=')
                            adsorbate_atoms.rotate(float(angle), axis.strip())
                elif isinstance(rotations, list):
                    for rot in rotations:
                        if isinstance(rot, dict):
                            adsorbate_atoms.rotate(rot.get('angle', 0), rot.get('axis', 'z'))
            except Exception as e:
                print(f"Warning: 应用旋转操作时出错: {e}")

        # Determine Adsorption Position
        position = (0, 0)
        offset = (0.5, 0.5) # Default
        
        try:
            if adsorption_site:
                # 1. 直接坐标输入 (最高优先级)
                if isinstance(adsorption_site, (list, tuple)):
                    assert all(isinstance(coord, (int, float)) for coord in adsorption_site), "adsorption_site 坐标必须是数字。"
                    position = (adsorption_site[0], adsorption_site[1])
                    print(f"使用用户指定的坐标: {position}")
                else:
                    raise ValueError("adsorption_site 参数应为坐标列表 [x, y]。若要指定类型，请使用 site_type 参数。")
            else:
                # 2. 基于类型的位点选择 (读取文件 或 实时计算)
                
                # 确定要读取的文件路径
                possible_json_path = None
                
                if adsorption_sites_path:
                    # Case 2.1: 用户显式指定了文件
                    if not os.path.exists(adsorption_sites_path):
                        print(f"Warning: 用户指定的吸附位点文件不存在: {adsorption_sites_path}")
                    elif os.path.isdir(adsorption_sites_path):
                        print(f"Warning: 用户指定的吸附位点路径是一个目录，而不是文件: {adsorption_sites_path}")
                    else:
                        possible_json_path = adsorption_sites_path
                        print(f"使用用户指定的位点文件: {possible_json_path}")
                else:
                    # Case 2.2: 尝试自动发现 (隐式便利性)
                    slab_name = Path(slab_path).stem
                    auto_path = f"{slab_name}_adsorption_sites.json"
                    if os.path.exists(auto_path):
                        possible_json_path = auto_path
                        print(f"自动发现关联的位点文件: {possible_json_path}")
                    else:
                        print(f"未找到默认关联的位点文件 ({auto_path})，将执行实时位点识别。")

                sites_data = None
                
                if possible_json_path:
                    try:
                        with open(possible_json_path, 'r') as f:
                            sites_data = json.load(f)
                        print(f"成功加载位点数据。")
                    except Exception as e:
                        print(f"警告: 读取位点文件失败 ({e})，将回退到内部识别逻辑。")
                
                selected_coord = None
                
                if sites_data:
                    # 检查是否需要进行 hollow -> fcc/hcp 的映射 (针对 (111) 面等)
                    # 这一步是为了确保行为一致性：无论读文件还是实时计算，在 (111) 面上请求 hollow 都优先给 fcc
                    available_keys = list(sites_data.keys())
                    if site_type == 'hollow' and ('fcc' in available_keys or 'hcp' in available_keys):
                        new_type = 'fcc' if 'fcc' in available_keys else 'hcp'
                        print(f"提示: 检测到六角密排面，已将通用的 '{site_type}' 自动映射为更精确的 '{new_type}' 位点。")
                        site_type = new_type

                    if site_type in sites_data:
                        # 从文件中获取
                        sites_list = sites_data[site_type]
                        if not sites_list:
                             raise ValueError(f"位点文件 {possible_json_path} 中类型 '{site_type}' 为空。")
                        
                        if site_rank >= len(sites_list):
                            print(f"警告: 请求的 rank {site_rank} 超出范围 (最大 {len(sites_list)-1})，将使用 rank 0。")
                            site_rank = 0
                        
                        site_info = sites_list[site_rank]
                        selected_coord = site_info['coordinate']
                        print(f"从文件选择位点: Type={site_type}, Rank={site_rank}, Coord={selected_coord}")
                    else:
                        # 文件存在但没有该类型 (且没被映射成功)
                        print(f"文件 {possible_json_path} 中不存在类型 '{site_type}'。可用类型: {available_keys}")
                        # 继续向下执行，进入内部识别逻辑作为最后的尝试
                        sites_data = None 
                    
                if sites_data is None:
                    # 文件不存在 或 文件中没有该类型 -> 内部识别 fallback
                    print(f"正在执行内部位点识别...")
                    
                    # 实时计算位点
                    sites = get_adsorption_sites(slab)
                    available_keys = list(sites.keys())

                    # 再次应用映射逻辑 (针对实时计算的情况)
                    if site_type == 'hollow' and ('fcc' in available_keys or 'hcp' in available_keys):
                         new_type = 'fcc' if 'fcc' in available_keys else 'hcp'
                         print(f"提示: (实时计算) 检测到六角密排面，已将通用的 '{site_type}' 自动映射为更精确的 '{new_type}' 位点。")
                         site_type = new_type
                    
                    # 检查请求的类型是否存在
                    if site_type not in sites:
                        raise ValueError(f"无法在表面找到类型为 '{site_type}' 的吸附位点。可用类型: {available_keys}")
                    
                    # 排序并选择
                    sorted_sites = sort_sites_by_center(slab, {site_type: sites[site_type]}, max_sites=site_rank+1)
                    target_sites = sorted_sites[site_type]
                    
                    if not target_sites:
                        raise ValueError(f"类型 '{site_type}' 的位点列表为空。")
                        
                    if site_rank >= len(target_sites):
                         site_rank = 0 # Fallback to closest
                    
                    selected_coord = target_sites[site_rank]['coord']
                    print(f"内部识别选择位点: Type={site_type}, Rank={site_rank}, Coord={selected_coord}")
                
                if selected_coord is None:
                     raise RuntimeError("未能确定有效的吸附位点坐标。")
                     
                position = (selected_coord[0], selected_coord[1])
                offset = None

            # 将吸附质添加到表面
            # Check PBC
            if not all(slab.pbc):
                 print("Warning: 输入slab结构不具备完整三维周期性，正在强制设置为三维周期性(PBC=[True, True, True])。")
                 slab.pbc = [True, True, True]
            
            add_adsorbate(slab, adsorbate_atoms, height=height, position=position, offset=offset, mol_index=mol_index)
            
        except Exception as e:
            raise RuntimeError(f"添加吸附物到表面失败！报错信息: {e}") from e
        
        # 输出结构文件
        try:
            write(output_file, slab)
        except Exception as e:
            raise RuntimeError(f"表面吸附结构写入文件失败: {str(e)}")
        else:
            adsorbate_path_name = str(Path(output_file).name)
            rel_output = os.path.relpath(output_file, cwd)
            print(f"表面吸附结构构建完成！构建的表面吸附结构被保存为: {adsorbate_path_name}")

            # 打印新结构信息
            stru_info = get_structure_info(slab)
            print_structure_info(stru_info)

            kwargs['tool_data'] = {'adsorbate_path': rel_output}
            os.chdir(cwd)
            register_path(self, kwargs, 'outputs_dir', rel_output)
            
    def inputShow(self, **kwargs):  
        return f"准备根据用户需求，从表面结构出发，构建表面吸附结构，并保存结构文件，任务输入参数为{kwargs['args']}。"
    
    def outputShow(self, kwargs):
        files = []
        if kwargs['tool_data'].get('adsorbate_path') and os.path.exists(kwargs['tool_data'].get('adsorbate_path')):
            files.append(kwargs['tool_data'].get('adsorbate_path'))
        return f"{kwargs['stdout']}", files

    def summary(self, kwargs):
        report = "stdout: " + kwargs["stdout"] + "\n" + "stderr: " + kwargs["stderr"] + "\n"
        return f"表面吸附结构构建结果：{report}。请你总结任务完成情况，提炼展示关键信息，并与用户进行对话沟通下一步细节！"


class stru_worker_interface_builder(Tool, calltype="python"):
    """
    用于构建两种不同材料之间的异质结界面的L2工具。该工具可以将两个表面结构沿指定轴方向堆叠，并自动检查晶格匹配度，确保构建的界面结构合理。该工具适用于研究异质结界面性质、界面电子结构、界面能等计算，可用于半导体异质结、金属-半导体接触、催化剂-载体界面等多种材料体系的界面构建。该工具默认表面真空层方向在Z轴方向，若目标结构真空层为非Z轴方向，需先调用晶格变换工具进行变换。
    注意事项:
        1. 输入的两个表面结构应当已经是优化过的稳定表面结构
        2. 界面距离参数对界面性质有重要影响，建议根据材料特性合理设置
        3. 如果晶格失配度过大，将无法构建合理的界面结构，工具会给出明确的错误提示
        4. 构建界面后，通常需要进行进一步的结构优化以获得稳定构型
    使用示例:
        构建Si(001)和Ge(001)之间的异质结界面:
        ```
        material1_path = "Si_001_surface.cif"
        material2_path = "Ge_001_surface.cif"
        stack_axis = 2  # 沿z轴堆叠
        interface_distance = 2.2  # 界面距离为2.2埃
        max_strain = 0.1  # 允许最大10%的晶格失配
        output_file = "Si_Ge_interface.cif"
        ```
    
    Args:
        material_slab1_path (str): [PATH_REQUIRED] 必需。 第一个表面结构文件的路径，支持多种格式，如.cif、.vasp(POSCAR)、.stru(STRU)等。
        material_slab2_path (str): [PATH_REQUIRED] 必需。 第二个表面结构文件的路径，支持多种格式，如.cif、.vasp(POSCAR)、.stru(STRU)等。
        output_file (str): 必需。输出的界面结构文件路径，支持多种格式，如.cif、.vasp(POSCAR)、.stru(STRU)等。
        note (str): 必需。由AI命名的任务备注，用于标识本次执行的具体任务点（例如 "Si001_Ge001_interface"）。
        stack_axis (int, optional): 可选。沿哪个轴方向堆叠两个表面，0表示x轴，1表示y轴，2表示z轴。默认值为2（z轴）。
        interface_distance (float, optional): 可选。两个表面之间的距离，单位为埃（Å）。默认值为2.5。
        max_strain (float, optional): 可选。允许的最大晶格失配度，表示为相对值。默认值为0.2（20%）。
    """
    DISPLAY_NAME = "异质结界面构建工具"
    CONDA_ENV = 'abacus-env'
    NETWORK = False
    collection_name = "ASE"
    PARTITION = "cpu"
    SIF = "abacus:1.0.5"
    LEVEL = 2
    
    def call(self, kwargs):
        cwd = os.getcwd()
        
        
        # 获取参数
        material1_path = kwargs['args'].get('material1_path')
        material2_path = kwargs['args'].get('material2_path')
        stack_axis = kwargs['args'].get('stack_axis', 2)
        interface_distance = kwargs['args'].get('interface_distance', 2.5)
        max_strain = kwargs['args'].get('max_strain', 0.2)
        output_file = kwargs['args'].get('output_file')
        
        try:
            # 检查文件是否存在
            if not os.path.exists(material1_path):
                raise FileNotFoundError(f"找不到第一个材料的结构文件: {material1_path}")
            if not os.path.exists(material2_path):
                raise FileNotFoundError(f"找不到第二个材料的结构文件: {material2_path}")
            
            # 读取结构
            slab1, _ = read_structure(str(material1_path))
            slab2, _ = read_structure(str(material2_path))
            
            # 确定面内轴
            axes = [0, 1, 2]
            if stack_axis not in axes:
                raise ValueError(f'无效的堆叠轴参数 stack_axis={stack_axis}，必须是0、1或2。')
            axis1, axis2 = [ax for ax in axes if ax != stack_axis]
            
            # 计算晶格矢量长度
            len1_a = np.linalg.norm(slab1.cell[axis1])
            len1_b = np.linalg.norm(slab1.cell[axis2])
            len2_a = np.linalg.norm(slab2.cell[axis1])
            len2_b = np.linalg.norm(slab2.cell[axis2])
            
            # 计算应变
            strain_a = abs(len1_a - len2_a) / ((len1_a + len2_a) / 2)
            strain_b = abs(len1_b - len2_b) / ((len1_b + len2_b) / 2)
            
            # 检查晶格匹配度
            if strain_a > max_strain or strain_b > max_strain:
                strain_info = (
                    f"晶格失配度过大:\n"
                    f"  - 轴 {axis1}: 应变 = {strain_a:.3f}\n"
                    f"  - 轴 {axis2}: 应变 = {strain_b:.3f}\n"
                    f"最大允许应变: {max_strain:.3f}"
                )
                print(strain_info)
                raise ValueError(strain_info)
            
            # 使用ASE堆叠表面
            interface = stack(
                slab1, slab2,
                axis=stack_axis,
                maxstrain=max_strain,
                distance=interface_distance
            )
            
            # 写入文件
            write(output_file, interface)
            rel_output = os.path.relpath(output_file, cwd)
            print(f"界面结构已成功保存至: {rel_output}")
            
            # 记录晶格信息
            cell_info = (
                f"界面结构晶格信息:\n"
                f"  - 晶格常数: a={interface.cell[0,0]:.3f}, b={interface.cell[1,1]:.3f}, c={interface.cell[2,2]:.3f} Å\n"
                f"  - 原子数: {len(interface)}\n"
                f"  - 界面应变: 轴{axis1}={strain_a:.3f}, 轴{axis2}={strain_b:.3f}"
            )
            print(cell_info)

            # 打印新结构信息
            stru_info = get_structure_info(interface)
            print_structure_info(stru_info)
            
            # 保存结果到kwargs
            kwargs['tool_data'] = {
                'interface_path': rel_output,
            }
            os.chdir(cwd)
            register_path(self, kwargs, 'outputs_dir', rel_output)
            
        except Exception as e:
            error_msg = f"界面结构构建失败: {str(e)}"
            print(error_msg)
            kwargs['tool_data'] = {
                'error': error_msg
            }
    
    def inputShow(self, **kwargs):
        material1 = kwargs['args'].get('material1_path', '未指定')
        material2 = kwargs['args'].get('material2_path', '未指定')
        stack_axis = kwargs['args'].get('stack_axis', 2)
        axis_name = {0: 'x轴', 1: 'y轴', 2: 'z轴'}.get(stack_axis, f'轴{stack_axis}')
        
        return f"准备构建异质结界面结构：\n\n" \
               f"- 第一个材料: {material1}\n" \
               f"- 第二个材料: {material2}\n" \
               f"- 堆叠方向: {axis_name}\n" \
               f"- 界面距离: {kwargs['args'].get('interface_distance', 2.5)} Å\n" \
               f"- 最大允许应变: {kwargs['args'].get('max_strain', 0.2) * 100}%"
    
    def outputShow(self, kwargs):
        files = []
        if 'tool_data' in kwargs and 'interface_path' in kwargs['tool_data']:
            interface_path = kwargs['tool_data']['interface_path']
            if os.path.exists(interface_path):
                files.append(interface_path)
        
        return f"{kwargs['stdout']}", files
    
    def summary(self, kwargs):
        report = "stdout: " + kwargs["stdout"] + "\n" + "stderr: " + kwargs["stderr"] + "\n"
        return f"异质结界面构建结果：{report}。请你总结任务完成情况，提炼展示关键信息，并与用户进行对话沟通下一步细节！"
