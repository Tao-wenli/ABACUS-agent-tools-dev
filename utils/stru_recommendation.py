"""
结构推荐算法模块

该模块提供基于稳定性、理论性、能量和空间群的结构推荐功能。
"""


def recommend_structures(structure_results, num_recommendations=1):
    """
    根据is_stable, theoretical, energy above hull和point group number从结构结果列表中推荐指定数量的结构。
    推荐方案：
    1. 先根据is_stable排序，True优先
    2. 再根据theoretical排序，False优先
    3. 再根据energy above hull排序，越小优先
    4. 最后根据point group number排序，越大优先
    
    Args:
        structure_results (list[dict]): 结构信息列表，每个字典包含结构的详细信息。
        num_recommendations (int, optional): 要推荐的结构数量，默认为1。
        
    Returns:
        list[dict]: 推荐的结构列表，按照is_stable, theoretical, energy above hull, point group number排序。
    """
    if not structure_results:
        return []

    sorted_results = sorted(structure_results, key=lambda x: (not x['is_stable'], x['theoretical'], x['energy_above_hull'] or 0, -x['spacegroup_number'] or 0))
    
    # 返回指定数量的推荐结构，不超过结果总数
    return sorted_results[:min(num_recommendations, len(sorted_results))]