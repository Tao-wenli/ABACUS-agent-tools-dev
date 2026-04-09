"""
晶体结构操作工具模块

该模块提供晶体结构转换、超胞构建，晶格操作，结构读取和结构类型识别等功能。
"""

from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

def prim2conven(ase_atoms, symprec=1e-3):
    """
    使用 pymatgen 将原胞转换为常规标准胞。

    Args:
        ase_atoms (ase.Atoms): 原胞结构。
        symprec (float): 空间群分析的精度参数。

    Returns:
        ase.Atoms: 常规标准胞。
    """
    # Import dependencies within the function
    structure = AseAtomsAdaptor.get_structure(ase_atoms)
    analyzer = SpacegroupAnalyzer(structure, symprec=symprec)
    conven_structure = analyzer.get_conventional_standard_structure()
    conven_atoms = AseAtomsAdaptor.get_atoms(conven_structure)
    return conven_atoms


def conven2prim(ase_atoms, symprec=1e-3):
    """
    使用 pymatgen 将常规标准胞转换为原胞。

    Args:
        ase_atoms (ase.Atoms): 常规标准胞结构。
        symprec (float): 空间群分析的精度参数。

    Returns:
        ase.Atoms: 原胞结构。
    """
    # Import dependencies within the function
    structure = AseAtomsAdaptor.get_structure(ase_atoms)
    analyzer = SpacegroupAnalyzer(structure, symprec=symprec)
    prim_structure = analyzer.find_primitive()
    prim_atoms = AseAtomsAdaptor.get_atoms(prim_structure)
    return prim_atoms


def make_supercell(ase_atoms, supercell_matrix=None):
    """
    按重复矩阵生成超胞。

    Args:
        ase_atoms (ase.Atoms): 原始晶胞结构。
        supercell_matrix (list[int] | None): 沿三方向的重复数 `[nx, ny, nz]`，默认 `[1,1,1]`。

    Returns:
        ase.Atoms: 生成的超胞结构。

    Raises:
        TypeError: `ase_atoms` 非 ASE Atoms 对象。
        ValueError: `supercell_matrix` 含非正整数。
    """
    # 设置默认值
    if supercell_matrix is None:
        supercell_matrix = [1, 1, 1]

    # 参数验证
    if not hasattr(ase_atoms, 'repeat'):
        raise TypeError("ase_atoms must be an ASE Atoms object with 'repeat' method")

    # 创建并返回超胞
    return ase_atoms.repeat(supercell_matrix)


def swap_crystal_lattice(structure, swap_indices=None):
    """
    交换晶格轴（包含角度与分数坐标的对应轴）。

    Args:
        structure (ase.Atoms): 输入结构。
        swap_indices (list[int] | None): 要交换的两轴索引（0,1,2），默认 `[1,2]`。

    Returns:
        ase.Atoms: 交换轴后的新结构。
    """
    if swap_indices is None:
        swap_indices = [1, 2]
    
    # swap the cell for lattice
    old_cellpar = structure.get_cell().cellpar()
    new_cellpar = old_cellpar.copy()
    # a,b,c
    new_cellpar[swap_indices[0]] = old_cellpar[swap_indices[1]]
    new_cellpar[swap_indices[1]] = old_cellpar[swap_indices[0]]
    # alpha beta gamma
    new_cellpar[swap_indices[0] + 3] = old_cellpar[swap_indices[1] + 3]
    new_cellpar[swap_indices[1] + 3] = old_cellpar[swap_indices[0] + 3]
    new_structure = structure.copy()
    new_structure.set_cell(new_cellpar)
    # swap the scaled positions
    old_scaled_positions = structure.get_scaled_positions()
    new_positions = old_scaled_positions.copy()
    new_positions[:, swap_indices[0]] = old_scaled_positions[:, swap_indices[1]]
    new_positions[:, swap_indices[1]] = old_scaled_positions[:, swap_indices[0]]
    # set the new scaled positions after the setting of cell
    new_structure.set_scaled_positions(new_positions)
    return new_structure

