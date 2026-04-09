"""
分子动力学分析工具模块

该模块提供分子动力学轨迹分析功能。
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import List, Union, Tuple, Dict


def calculate_rdf(traj_file, elements, rmax=6.0, nbins=100, start=0, end=-1, stride=1, output_dir="."):
    """
    计算分子动力学轨迹的径向分布函数(RDF)
    
    Args:
        traj_file (str or Path): ASE轨迹文件的路径
        elements (List[Union[List[str], str]]): 要计算RDF的元素对列表，支持两种格式：
            - 嵌套列表格式：[["O", "H"], ["O", "O"]]
            - 字符串格式：["O-H", "O-O"]
        rmax (float): RDF计算的最大距离，单位为埃(Å)
        nbins (int): RDF直方图的bin数量
        start (int): 用于RDF计算的轨迹起始帧索引
        end (int): 用于RDF计算的轨迹结束帧索引，-1表示使用所有可用帧
        stride (int): 轨迹帧的采样间隔
        output_dir (str or Path): 输出文件的目录
        
    Returns:
        Tuple[Dict, List[str]]: 包含两个元素的元组:
            - 第一个元素是计算结果字典，键为元素对，值为包含r和rdf数组的字典
            - 第二个元素是生成的图像文件路径列表
    
    Raises:
        FileNotFoundError: 如果指定的轨迹文件不存在
        ValueError: 如果elements参数格式不正确或计算过程中出现错误
        RuntimeError: 如果RDF计算失败
    """
    from ase.io import read
    from ase.geometry.analysis import Analysis
    from scipy.signal import find_peaks
    
    # 检查轨迹文件是否存在
    traj_path = Path(traj_file).absolute()
    if not traj_path.exists():
        raise FileNotFoundError(f"轨迹文件 {traj_path} 不存在")
    
    # 将元素对格式标准化为内部使用的格式
    normalized_elements = []
    for elem_pair in elements:
        if isinstance(elem_pair, str) and "-" in elem_pair:
            # 原始格式: "O-H"
            normalized_elements.append(elem_pair)
        elif isinstance(elem_pair, list) and len(elem_pair) == 2:
            # 新格式: ["O", "H"]
            elem1, elem2 = elem_pair
            if not isinstance(elem1, str) or not isinstance(elem2, str):
                raise ValueError(f"元素对 {elem_pair} 中的元素必须是字符串")
            normalized_elements.append(f"{elem1}-{elem2}")
        else:
            raise ValueError(f"元素对 '{elem_pair}' 格式不正确，应为 'A-B' 字符串或 ['A', 'B'] 列表格式")
    
    # 创建输出目录
    output_path = Path(output_dir).absolute()
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 读取轨迹文件
    print(f"正在读取轨迹文件: {traj_path}")
    try:
        traj = read(traj_path, index=":")
    except Exception as e:
        raise RuntimeError(f"读取轨迹文件失败: {e}")
    
    # 处理轨迹帧范围
    if end == -1:
        end = len(traj)
    else:
        end = min(end, len(traj))
    
    if start >= end:
        raise ValueError(f"起始帧 {start} 必须小于结束帧 {end}")
    
    frames = traj[start:end:stride]
    frame_count = len(frames)
    print(f"将使用 {frame_count} 帧进行RDF计算 (从 {start} 到 {end-1}，步长为 {stride})")
    
    # 计算每个元素对的RDF
    results = {}
    image_files = []
    
    for elem_pair in normalized_elements:
        elem1, elem2 = elem_pair.split("-")
        print(f"计算 {elem1}-{elem2} 的径向分布函数...")
        
        try:
            # 初始化RDF数组
            rdf = np.zeros(nbins)
            bins = np.linspace(0, rmax, nbins+1)
            bin_centers = 0.5 * (bins[1:] + bins[:-1])
            
            # 对每一帧计算RDF并累加
            for i, frame in enumerate(frames):
                ana = Analysis(frame)
                # 获取指定元素的原子索引
                indices1 = [atom.index for atom in frame if atom.symbol == elem1]
                indices2 = [atom.index for atom in frame if atom.symbol == elem2]
                
                if not indices1 or not indices2:
                    print(f"警告: 在第 {i+start} 帧中未找到元素 {elem1} 或 {elem2}")
                    continue
                
                # 计算RDF
                this_rdf, _ = ana.get_rdf(indices1, indices2, rmax, nbins, return_dists=True)
                rdf += this_rdf
            
            # 归一化RDF
            if frame_count > 0:
                rdf /= frame_count
            
            # 保存结果
            results[elem_pair] = {"r": bin_centers, "rdf": rdf}
            
            # 保存到文件
            output_file = output_path / f"rdf_{elem1}_{elem2}.txt"
            np.savetxt(output_file, np.column_stack((bin_centers, rdf)), 
                       header=f"r(Å)\tRDF\n{elem1}-{elem2} RDF from {frame_count} frames", 
                       fmt="%.6f")
            print(f"RDF数据已保存到: {output_file}")
            
            # 绘制RDF图
            plt.figure(figsize=(10, 6))
            plt.plot(bin_centers, rdf, '-', linewidth=2)
            plt.xlabel('r (Å)', fontsize=14)
            plt.ylabel('g(r)', fontsize=14)
            plt.title(f'{elem1}-{elem2} RDF', fontsize=16)
            plt.grid(True, alpha=0.3)
            
            # 找出RDF的主要峰值
            peaks, _ = find_peaks(rdf, height=1.0)
            if len(peaks) > 0:
                for peak in peaks:
                    plt.axvline(x=bin_centers[peak], color='r', linestyle='--', alpha=0.5)
                    plt.text(bin_centers[peak], rdf[peak], f'{bin_centers[peak]:.2f} Å', 
                            fontsize=12, ha='center')
            
            plt_file = output_path / f"rdf_{elem1}_{elem2}.png"
            plt.savefig(plt_file, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"RDF图像已保存到: {plt_file}")
            image_files.append(str(plt_file))
            
            # 分析RDF特征
            if len(peaks) > 0:
                print(f"{elem1}-{elem2} RDF主要峰值位置: {', '.join([f'{bin_centers[p]:.3f} Å' for p in peaks])}")
                first_peak = peaks[0]
                print(f"{elem1}-{elem2} 第一配位壳层距离: {bin_centers[first_peak]:.3f} Å")
                
                # 估算配位数
                # 配位数可以通过积分第一个峰到第一个谷的RDF来估算
                if len(peaks) > 1:
                    valley_candidates = np.where(rdf[first_peak:peaks[1]] < 1.0)[0]
                    if len(valley_candidates) > 0:
                        first_valley = first_peak + valley_candidates[0]
                        r1, r2 = bin_centers[first_peak], bin_centers[first_valley]
                        dr = (r2 - r1) / (first_valley - first_peak)
                        
                        # 计算从第一个峰到第一个谷的积分
                        integral = 0
                        for j in range(first_peak, first_valley):
                            integral += 4 * np.pi * bin_centers[j]**2 * rdf[j] * dr
                        
                        # 如果是同种元素，需要除以2以避免重复计数
                        if elem1 == elem2:
                            integral /= 2
                        
                        print(f"{elem1}-{elem2} 估计的第一配位壳层配位数: {integral:.2f}")
        
        except Exception as e:
            print(f"计算 {elem_pair} 的RDF时出错: {e}")
            continue
    
    # 输出总结信息
    print(f"\n已完成 {len(results)} 个元素对的RDF计算")
    print(f"结果文件保存在目录: {output_path}")
    
    return results, image_files