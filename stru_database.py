import os
import json
from typing import List, Union
from adam_community.tool import Tool
from pathlib import Path
from mp_api.client import MPRester
from pymatgen.io.ase import AseAtomsAdaptor
from ase.io import write
from mp_api.client import MPRester
from pymatgen.io.ase import AseAtomsAdaptor
from ase.io import write
from utils.stru_recommendation import recommend_structures
from utils.path_registry import register_path
from utils.stru_read import get_structure_info, print_structure_info
from utils.stru_operations import prim2conven

MP_API_KEY = "OR3O6xe5rqZz3CPS8lmr80vN61Zr71tp"

class stru_worker_mp_searcher(Tool, calltype="python"):
    """
    用于从Materials Project网站搜索晶体结构信息的L2工具。该工具的输入需要是合理的化学式或化学元素组成。若用户没有提供合理的化学式或化学元素组成，请你通过自己的知识或联网搜索补全。
    
    Args:
        search_mode (str): 必需。搜索模式，可选值为"formula"（按化学式精确搜索）或"elements"（按元素组成搜索）。默认为"formula"。
        note (str): 必需。由AI命名的任务备注，用于标识本次执行的具体任务点（例如 "Fe_mp_search"）。
        chem_formula (str, optional): 可选。当search_mode为"formula"时，表示目标化学式，例如"Fe2O3"表示搜索三氧化二铁相关晶体，"TiO2"表示搜索二氧化钛相关晶体。默认为None。
        elements (str, optional): 可选。当search_mode为"elements"时，表示要搜索的元素组合，例如"Fe,O"。多个元素用逗号分隔。默认为None。
        exact_match (int, optional): 可选。当search_mode为"elements"时的匹配模式。1表示精确匹配（仅包含指定元素），0表示模糊匹配（包含指定元素，可有其他元素）。默认为1。
        spacegroup_number (int, optional): 可选。指定空间群编号 (1-230) 进行筛选。例如 225 代表 Fm-3m。默认为None。
        spacegroup_symbol (str, optional): 可选。指定空间群符号进行筛选。例如 "Fm-3m"。默认为None。
        num_recommendations (int, optional): 可选。要推荐的结构数量。默认为6（化学式搜索模式）或12（元素搜索模式）。
        
    Raises:
        RuntimeError: 当从Materials Project获取结构信息失败时，会抛出运行时错误。
        ValueError: 当提供的搜索模式无效或缺少必要参数时，会抛出值错误。
    """
    DISPLAY_NAME = "Materials Project结构搜索工具"
    CONDA_ENV = 'abacus-env'
    NETWORK = True  # 需要网络连接访问Materials Project
    collection_name = "mp-api"
    PARTITION = "cpu"
    SIF = "abacus:1.0.5"
    LEVEL = 2

    def call(self, kwargs):
        
        search_mode = kwargs['args'].get('search_mode', 'formula')
        spacegroup_number = kwargs['args'].get('spacegroup_number')
        spacegroup_symbol = kwargs['args'].get('spacegroup_symbol')
        
        api_key = MP_API_KEY
        cwd = os.getcwd()
        
        
        # 构建额外的搜索参数
        extra_filters = {}
        if spacegroup_number:
            extra_filters['spacegroup_number'] = int(spacegroup_number)
        if spacegroup_symbol:
            spacegroup_symbol = spacegroup_symbol.replace(" ", "").strip()
            extra_filters['spacegroup_symbol'] = spacegroup_symbol

        # 根据搜索模式确定参数和推荐数量
        if search_mode == 'formula':
            chem_formula = kwargs['args'].get('chem_formula', None)
            chem_formula = kwargs['args'].get('chem_formula', None)
            if not chem_formula:
                raise ValueError("按化学式精确搜索模式下，必须提供'chem_formula'参数")
            search_term = chem_formula
            default_num_recommendations = 6
        elif search_mode == 'elements':
            elements = kwargs['args'].get('elements', None)
            elements = kwargs['args'].get('elements', None)
            if not elements:
                raise ValueError("按元素组成搜索模式下，必须提供'elements'参数")
            element_list = [e.strip() for e in elements.split(',')]
            exact_match = kwargs['args'].get('exact_match', 1)  # 默认为精确匹配
            # 验证exact_match参数
            if exact_match not in [0, 1]:
                raise ValueError("exact_match参数必须为0（模糊搜索）或1（精确搜索）")
            default_num_recommendations = 12
        else:
            raise ValueError("无效的搜索模式。请使用'formula'（按化学式精确搜索）或'elements'（按元素组成搜索）")
        
        num_recommendations = kwargs['args'].get('num_recommendations', default_num_recommendations)
        
        try:
            # 连接到Materials Project
            with MPRester(api_key=api_key) as mpr:
                # 根据搜索模式执行不同的搜索
                if search_mode == 'formula':
                    # 按化学式精确搜索
                    docs = mpr.materials.summary.search(
                        formula=search_term,
                        **extra_filters
                    )
                    search_description = f"化学式为{search_term}"
                else:
                    # 按元素组成模糊搜索
                    docs = mpr.materials.summary.search(
                        elements=element_list,  # 传入元素列表，而不是字符串
                        **extra_filters
                    )
                    if exact_match == 1:
                        search_description = f"仅包含元素{', '.join(element_list)}"
                    else:
                        search_description = f"包含元素{', '.join(element_list)}"
            
                if extra_filters:
                    search_description += f" 且空间群为 {extra_filters}"
            
                # 处理结果
                results = []
                for doc in docs:
                    # 如果是按元素搜索模式，需要根据exact_match参数进行过滤
                    if search_mode == 'elements':
                        # 从结构中提取元素集合
                        structure_elements = set([str(element) for element in doc.structure.composition.elements])
                        target_elements = set(element_list)
                        
                        if exact_match == 1:
                            # 精确匹配：只保留元素集合完全匹配的结构
                            if structure_elements != target_elements:
                                continue
                        else:
                            # 模糊匹配：只保留包含所有目标元素的结构（可以有其他元素）
                            if not target_elements.issubset(structure_elements):
                                continue
                    
                    info_of_searched_stru = {
                        'material_id': doc.material_id,
                        'formula': doc.formula_pretty,
                        'is_stable': doc.is_stable,
                        'theoretical': doc.theoretical,
                        'formation_energy_per_atom': doc.formation_energy_per_atom,
                        'energy_above_hull': doc.energy_above_hull,
                        'crystal_system': str(doc.symmetry.crystal_system),
                        'spacegroup_symbol': doc.symmetry.symbol,
                        'spacegroup_number': doc.symmetry.number,
                        'num_sites': len(doc.structure)
                    }
                    results.append(info_of_searched_stru)
                
        except Exception as e:
            raise RuntimeError(f"从Materials Project获取结构信息失败! 报错信息: {str(e)}") from e
                
        try:
            # 按结构推荐方案排序结构
            if results:
                # 使用推荐结构函数对所有搜索到的结构排序
                sorted_structures = recommend_structures(results, len(results))
                recommended_structures = sorted_structures[:num_recommendations]

                print(f"成功从Materials Project获取了{len(results)}个{search_description}的结构信息，并从中推荐{num_recommendations}个结构。")
                print(f"\n### 推荐的结构信息（按推荐程度排序）\n")
                print("| 排名 | ID | 化学式 | 稳定 | 合成 | 形成能(eV/atom) | E_hull(eV/atom) | 晶系 | 空间群 | 原子数 |")
                print("| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- | :---: |")
                
                for i, recommended in enumerate(recommended_structures, 1):
                    print(f"| {i} | {recommended['material_id']} | {recommended['formula']} | {'是' if recommended['is_stable'] else '否'} | {'是' if not recommended['theoretical'] else '否'} | {recommended['formation_energy_per_atom']:.3f} | {recommended['energy_above_hull']:.4f} | {recommended['crystal_system']} | {recommended['spacegroup_symbol']} ({recommended['spacegroup_number']}) | {recommended['num_sites']} |")
                
                # 保存排序后结果到JSON文件
                results_save_filename = 'mp_search_results.json'
                with open(results_save_filename, 'w') as f:
                    json.dump(sorted_structures, f, indent=2)
                print(f"\n搜索结果已排序并保存到{results_save_filename}文件中。")
                
                kwargs['tool_data'] = {
                    'results_file': results_save_filename,
                    'search_mode': search_mode,
                    'search_term': search_term if search_mode == 'formula' else ','.join(element_list)
                }
                os.chdir(cwd)
                rel_results = os.path.relpath(results_save_filename, cwd)
                register_path(self, kwargs, 'outputs_dir', rel_results)
                
            else:
                print(f"未找到{search_description}的结构。")
                kwargs['tool_data'] = {
                    'results_file': None, 
                    'search_mode': search_mode,
                    'search_term': search_term if search_mode == 'formula' else ','.join(element_list)
                }
        except Exception as e:
            raise RuntimeError(f"从Materials Project搜索结果中推荐结构并保存失败: {str(e)}") from e

    def inputShow(self, **kwargs):
        search_mode = kwargs['args'].get('search_mode', 'formula')
        
        if search_mode == 'formula':
            chem_formula = kwargs['args'].get('chem_formula', '未指定')
            return f"准备从Materials Project按化学式精确搜索{chem_formula}的晶体结构信息。"
        elif search_mode == 'elements':
            elements = kwargs['args'].get('elements', '未指定')
            element_list = [e.strip() for e in elements.split(',')] if elements else []
            exact_match = kwargs['args'].get('exact_match', 1)
            if exact_match == 1:
                return f"准备从Materials Project按元素组成精确搜索仅包含{', '.join(element_list)}的晶体结构信息。"
            else:
                return f"准备从Materials Project按元素组成模糊搜索包含{', '.join(element_list)}的晶体结构信息。"
        else:
            return f"准备从Materials Project搜索晶体结构信息（搜索模式：{search_mode}）。"

    def outputShow(self, kwargs):
        files = []
        tool_data = kwargs.get('tool_data', {})
        results_file = tool_data.get('results_file')
        if results_file and os.path.exists(results_file):
            files.append(results_file)
            
        # 获取搜索模式和搜索词
        search_mode = tool_data.get('search_mode', 'formula')
        search_term = tool_data.get('search_term', '未指定')
        
        # 构建搜索描述
        if search_mode == 'formula':
            search_description = f"化学式为{search_term}"
            mode_description = "按化学式精确搜索"
        else:
            # 从kwargs['args']获取exact_match参数来确定搜索模式描述
            exact_match = kwargs['args'].get('exact_match', 1)
            if exact_match == 1:
                search_description = f"仅包含元素{search_term}"
                mode_description = "按元素组成精确搜索"
            else:
                search_description = f"包含元素{search_term}"
                mode_description = "按元素组成模糊搜索"
            
        # 添加搜索模式和搜索词到输出
        output = f"{kwargs['stdout']}\n\n搜索模式：{mode_description}\n"
        output += f"搜索条件：{search_description}"
        
        return output, files

    def summary(self, kwargs):
        report = "stdout: " + kwargs["stdout"] + "\n" + "stderr: " + kwargs["stderr"] + "\n"
        
        # 获取搜索模式和搜索词
        search_mode = kwargs['tool_data'].get('search_mode', 'formula')
        search_term = kwargs['tool_data'].get('search_term', '未指定')
        
        # 构建搜索描述
        if search_mode == 'formula':
            mode_str = "按化学式精确搜索"
        else:
            # 从kwargs['args']获取exact_match参数来确定搜索模式描述
            exact_match = kwargs['args'].get('exact_match', 1)
            mode_str = "按元素组成精确搜索" if exact_match == 1 else "按元素组成模糊搜索"
        
        return f"Materials Project数据库结构搜索（{mode_str}：{search_term}）搜索情况：{report}。推荐的材料ID列表为：{kwargs['tool_data'].get('recommended_material_ids', '无')}。请你总结任务完成情况，提炼关键信息，以美观的markdown格式展示，并与用户进行对话沟通下一步细节！"


class stru_worker_mp_downloader(Tool, calltype="python"):
    """
    用于从Materials Project数据库下载特定ID的晶体结构的L2工具。该工具会基于目标结构的ID，从Materials Project数据库内下载结构并保存为用户指定的格式。若用户没有特别需求，在调用此工具时，可以根据Materials Project结构搜索工具的推荐优先级选择需要下载的结构。默认下载传统晶胞(conventional cell)。
    
    Args:
        material_id (str): 必需。Materials Project的材料ID，例如'mp-1234'。这一ID一般可以从Materials Project结构搜索工具中获得，或者由用户自行输入。这一ID仅由"mp-[数字]"组成，禁止包含空格。
        note (str): 必需。由AI命名的任务备注，用于标识本次执行的具体任务点（例如 "Fe_mp_download"）。
        output_file (str): 必需。晶格模型文件存储路径。支持多种格式，如.cif、.vasp(POSCAR)、.stru(STRU)等。
        conventional (int, optional): 可选。是否转化为传统晶胞。0表示下载原胞（默认），1表示转化为传统晶胞。一般的，传统晶胞适合进行后续表面切面构建等建模操作，而原胞适合进行能带计算。默认为1。
    """
    DISPLAY_NAME = "Materials Project结构下载工具"
    CONDA_ENV = 'abacus-env'
    NETWORK = True  # 需要网络连接访问Materials Project
    collection_name = "mp-api"
    PARTITION = "cpu"
    SIF = "abacus:1.0.5"
    LEVEL = 2

    def call(self, kwargs):
        material_id = kwargs['args'].get('material_id')
        output_file = kwargs['args'].get('output_file')
        conventional = kwargs['args'].get('conventional', 1)
        api_key = MP_API_KEY
        cwd = os.getcwd()
        
        
        if not material_id or not isinstance(material_id, str):
            raise ValueError("请提供有效的Materials Project材料ID，例如'mp-1234'。")
        
        # 简单的parser逻辑来确保输入解析稳健性
        material_id = material_id.replace(" ", "").strip()
        
        try:
            # 连接到Materials Project并下载结构
            with MPRester(api_key=api_key) as mpr:
                structure = mpr.get_structure_by_material_id(material_id)
                
                # 将pymatgen结构转换为ASE结构
                ase_atoms = AseAtomsAdaptor.get_atoms(structure)

                # 如果需要转化为传统晶胞
                if conventional == 1:
                    print("正在将结构转化为传统晶胞(conventional cell)...")
                    ase_atoms = prim2conven(ase_atoms)
                
                # 保存结构文件
                write(output_file, ase_atoms)
                
                rel_output = os.path.relpath(str(output_file), cwd)
                stru_type = "传统晶胞" if conventional == 1 else "原胞"
                print(f"成功从Materials Project下载结构 {material_id} ({stru_type}) 并保存为 {rel_output}。")

                # # 统一结构信息识别输出
                stru_info = get_structure_info(ase_atoms, vacuum_detect_thr=6.0, cubic_min_length=9.8, symprec_decimal=2)
                print_structure_info(stru_info)
                
                kwargs['tool_data'] = {
                    'structure_path': rel_output,
                }
                os.chdir(cwd)
                register_path(self, kwargs, 'outputs_dir', rel_output)
        except Exception as e:
            raise RuntimeError(f"从Materials Project下载结构失败: {str(e)}") from e

    def inputShow(self, **kwargs):
        material_id = kwargs['args'].get('material_id')
        conventional = kwargs['args'].get('conventional', 1)
        stru_type = "传统晶胞(conventional cell)" if conventional == 1 else "原胞(primitive cell)"
        return f"准备从Materials Project下载材料ID为{material_id}的晶体结构，并保存为{stru_type}。"

    def outputShow(self, kwargs):
        files = []
        if kwargs['tool_data'].get('structure_path') and os.path.exists(kwargs['tool_data'].get('structure_path')):
            files.append(kwargs['tool_data'].get('structure_path'))
        return f"{kwargs['stdout']}", files

    def summary(self, kwargs):
        report = "stdout: " + kwargs["stdout"] + "\n" + "stderr: " + kwargs["stderr"] + "\n"
        return f"Materials Project数据库结构下载情况：{report}。请你总结任务完成情况，提炼展示关键信息，并与用户进行对话沟通下一步细节！"
