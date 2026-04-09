
import json
import os
from typing import List

def load_selected_atoms(file_path: str, required: bool = True) -> List[int]:
    """
    从由 stru_basic_selector 生成的 JSON 文件中加载选定的原子索引。
    
    Args:
        file_path (str): JSON 文件路径。
        required (bool): 是否强制要求文件路径非空。默认为 True。
        
    Returns:
        List[int]: 选定的原子索引列表（从1开始）。如果未找到原子或文件为空，返回空列表。
        
    Raises:
        ValueError: 如果 required 为 True 且 file_path 为空。
        FileNotFoundError: 如果文件不存在。
        RuntimeError: 如果读取或解析 JSON 失败。
    """
    if not file_path:
        if required:
            raise ValueError("Atom selection file path is required.")
        return []
        
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Atom selection file not found: {file_path}")
        
    try:
        with open(file_path, 'r') as f:
            data = json.load(f)
            selected_atoms = data.get('selected_atoms', [])
            
        if not selected_atoms:
            print(f"Warning: No atoms found in {file_path}")
            
        return selected_atoms
    except Exception as e:
        raise RuntimeError(f"Failed to read selected atoms from file {file_path}: {e}")
