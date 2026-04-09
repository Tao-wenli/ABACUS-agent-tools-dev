"""
吸附相关的结构操作工具模块

该模块提供吸附分子取向调整、表面吸附位点识别等功能。
"""

import numpy as np
from ase import Atoms
from pymatgen.analysis.adsorption import AdsorbateSiteFinder
from pymatgen.io.ase import AseAtomsAdaptor

def apply_default_orientation(adsorbate_atoms, formula):
    """
    为常见分子应用合理的默认取向。
    
    Args:
        adsorbate_atoms (Atoms): 分子Atoms对象。
        formula (str): 化学式。
        
    Returns:
        tuple: (updated_atoms, mol_index)
            - updated_atoms: 旋转后的Atoms对象。
            - mol_index: 推荐的锚点原子索引。
    """
    # 获取符号以查找索引
    symbols = adsorbate_atoms.get_chemical_symbols()
    
    # 默认值
    rotations = []
    mol_index = 0
    
    if formula == 'CO':
        # C端朝下（垂直）。ASE默认是垂直的。
        # 我们希望C作为锚点。
        if 'C' in symbols:
            mol_index = symbols.index('C')
            
    elif formula == 'NO':
        # N端朝下（垂直）。
        # N有未配对电子，倾向于结合金属。
        if 'N' in symbols:
            mol_index = symbols.index('N')
            
    elif formula == 'N2':
        # 垂直吸附（End-on）。
        # 类似于CO，通常垂直。
        # ASE构建的N2默认是沿Z轴，但中心在原点(0,0,0)，即一个N在z>0，一个在z<0
        # 我们需要指定底部的N为锚点，否则add_adsorbate可能会以几何中心对齐
        # 实际上ase.build.molecule('N2')给出的是N(0,0,0.55), N(0,0,-0.55)
        # 所以默认就是垂直的。我们只需指定z<0的那个N为锚点。
        # 查找z坐标最小的N
        pos = adsorbate_atoms.get_positions()
        min_z_idx = np.argmin(pos[:, 2])
        mol_index = min_z_idx

    elif formula == 'O2':
        # 平行吸附（Side-on）。
        # O2倾向于平躺以最大化轨道重叠或作为解离前驱态。
        # ASE默认垂直，需旋转90度。
        rotations = [{'axis': 'y', 'angle': 90}]
        # 锚点不重要
        
    elif formula == 'H2O':
        # O端朝下，H端朝上。
        # ASE默认：O在H上方(O z>0, H z<0) 或者相反。
        # 通常ASE H2O位于xy平面或垂直？
        # 假设ASE构建的H2O H在O下方，我们需要翻转它使H向上。
        rotations = [{'axis': 'x', 'angle': 180}]
        if 'O' in symbols:
            mol_index = symbols.index('O')
            
    elif formula == 'NH3':
        # N端朝下（孤对电子），H端朝上。
        # ASE默认可能是N在原点，H在下方。
        # 旋转180度使H向上。
        rotations = [{'axis': 'x', 'angle': 180}]
        if 'N' in symbols:
            mol_index = symbols.index('N')

    elif formula == 'H2':
        # 平行于表面。
        # ASE默认：沿Z轴垂直。
        # 绕Y轴旋转90度。
        rotations = [{'axis': 'y', 'angle': 90}]
        
    elif formula == 'C2H4':
        # 乙烯 (C2H4)
        # 验证结果: Z-span 2.475, H在底部。说明C=C键垂直或倾斜。
        # 期望: 垂直于Z轴 (平躺, Side-on, pi-mode) 或 垂直吸附(di-sigma mode)?
        # 用户要求: "一般垂直于Z轴方向" (即分子平面垂直于Z轴? 还是C-C键垂直?)
        # 通常乙烯在金属表面是平躺的 (C-C平行于表面)。
        # ASE默认构建可能是垂直的(C-C沿Z轴)或者平面垂直于Z轴?
        # 验证数据显示 H(Z=-1.2), H(Z=1.2)，跨度大，说明C-C可能是竖着的或者H竖着的。
        # 实际上ASE C2H4是平面的，如果在XY平面，Z跨度应该是0。
        # 这里Z跨度大，说明默认是立起来的。
        # 我们需要旋转90度让它平躺。
        rotations = [{'axis': 'x', 'angle': 90}]
        # 锚点不重要，平躺即可。

    elif formula in ['CH3', 'C2H5', 'C3H7']:
        # 烷基 (Methyl, Ethyl, Propyl)
        # 验证结果: CH3 Z-span 0.0 (平面?) -> 不对，CH3应该是金字塔或平面。
        # ASE G2 CH3是平面的 (D3h)。
        # 用户要求: "一般碳朝下"
        # 默认平面构型，C和H z都为0。
        # 如果直接吸附，C和H都在表面。
        # 我们希望C接触表面，H向上。所以不需要旋转? 
        # 等等，如果是平面的，吸附成键后会变成四面体。
        # 作为初始猜测，C-down是关键。
        # 如果是平面的，指定C为锚点即可。
        if 'C' in symbols:
            mol_index = symbols.index('C')

    elif formula in ['CH3OH', 'CH3CH2OH', 'HCOOH', 'CH3COOH']:
        # 醇类 (Methanol, Ethanol) 和 酸类 (Formic acid, Acetic acid)
        # 验证结果: Z跨度大 (~1.8)，H在最下。
        # 用户要求: "一般O朝下" (醇) / "一般羟基的O朝下" (酸)
        # ASE构建的分子通常H在两端。
        # 我们需要让羟基O (OH group) 朝下。
        # 策略: 找到羟基O (连接H的O) 和 那个H。
        # 旋转使得 O-H 键中的 O 在最下方。
        # 简单起见，先指定 O 为锚点。
        # 如果默认 H 在最下，可能需要翻转。
        # 验证数据显示 Bottom atom: H。
        # 尝试翻转 180 度? 或者更复杂的旋转?
        # 简单翻转可能不够，因为分子是非线性的。
        # 启发式: 找到 O 原子，指定其为锚点。
        # 检查 O 的 Z 坐标。如果 O 在 H 上方很多，可能需要翻转。
        # 对醇/酸，通常通过 O-H 的 O 结合 (脱氢后变成 Alkoxy/Carboxylate)。
        # 保持完整分子吸附时，也是 O 靠近表面。
        # 强制指定 O 为锚点。
        # 如果存在多个O (酸)，优先选择羟基O (单键O)。
        # 简单逻辑: 选最靠下的 O，或者直接选第一个 O。
        target_o_idx = -1
        # 尝试找连接H的O (简单距离判断太复杂，这里简化)
        # 找Z坐标最小的O?
        o_indices = [i for i, s in enumerate(symbols) if s == 'O']
        if o_indices:
            # 默认选第一个O，通常是功能团O
            mol_index = o_indices[0] 
            # 检查是否需要翻转 (如果所有O都在高处)
            pos = adsorbate_atoms.get_positions()
            z_coords = pos[:, 2]
            if pos[mol_index, 2] > np.mean(z_coords):
                rotations = [{'axis': 'x', 'angle': 180}]

    elif formula in ['CH3O', 'CH3S', 'CH3CH2O', 'CH3CH2S']:
        # 甲氧基/乙氧基/甲巯基 (Methoxy/Ethoxy/Methylthio)
        # 验证结果: CH3O Z-span 1.8, H在下。
        # 用户要求: "一般O/S/N朝下"
        # 这是一个自由基，通常 O/S 只有单键连接 C，另一端有未配对电子。
        # 应该让 O/S 端垂直朝下。
        # 验证显示 H 在下，说明可能 C-H 端朝下。
        # 需要翻转。
        target_symbol = 'S' if 'S' in formula else 'O'
        if target_symbol in symbols:
            target_idx = symbols.index(target_symbol)
            mol_index = target_idx
            # 检查朝向
            pos = adsorbate_atoms.get_positions()
            # 如果 O/S 在 C 上方，翻转
            c_idx = symbols.index('C')
            if pos[target_idx, 2] > pos[c_idx, 2]:
                 rotations = [{'axis': 'x', 'angle': 180}]

    elif formula == 'C6H6':
        # 苯 (Benzene)
        # 验证结果: Z-span 0.0 (平面)。
        # 用户要求: "一般垂直于Z轴" (即分子平面平行于表面，Flat)。
        # 验证显示 Z-span 0，说明已经在 XY 平面。
        # 已经是 Flat 的，不需要旋转。
        pass

    elif formula == 'C2H2':
        # 乙炔 (Acetylene)
        # 验证结果: Z-span 3.3, 线性。
        # 用户要求: "和N2类似" (即 End-on? 还是 Side-on?)
        # 通常乙炔在金属表面也是平躺的 (Side-on) 或者 di-sigma/pi 键合。
        # 但用户说 "和N2类似"，N2在我们的代码中是 End-on (垂直)。
        # 如果用户指垂直吸附 (C-C垂直表面)，则无需旋转 (ASE默认沿Z轴)。
        # 指定底部的 C 为锚点。
        pos = adsorbate_atoms.get_positions()
        c_indices = [i for i, s in enumerate(symbols) if s == 'C']
        min_z_c = min(c_indices, key=lambda i: pos[i, 2])
        mol_index = min_z_c

    elif formula in ['H3CNH2', 'CH3CH2NH2', 'CH3NH2']:
        # 胺类 (Amines)
        # 验证结果: Z-span ~1.7, H在下。
        # 用户要求: "N端吸附"
        # N 有孤对电子，N-down。
        # 验证显示 H 在最下，说明可能是 CH3/NH2 的 H 朝下。
        # 同样需要翻转，确保 N 在最下。
        if 'N' in symbols:
            n_idx = symbols.index('N')
            mol_index = n_idx
            pos = adsorbate_atoms.get_positions()
            # 检查 N 是否在 C 上方 (简单的相对位置判断)
            # 或者检查 N 是否在几何中心上方
            if pos[n_idx, 2] > np.mean(pos[:, 2]):
                 rotations = [{'axis': 'x', 'angle': 180}]

    elif formula in ['NH2', 'SH']:
        # 自由基 (Amino, Mercapto)
        # 验证结果: NH2 (H在下, N在上), SH (H在下, S在上)。
        # 用户要求: "和OH类似" (即 O/S/N 垂直朝下)。
        # 现状是 X 在上，需要翻转 180 度。
        target_symbol = symbols[0] # N or S usually first in formula but check symbols
        if 'N' in symbols: target_symbol = 'N'
        elif 'S' in symbols: target_symbol = 'S'
        
        target_idx = symbols.index(target_symbol)
        mol_index = target_idx
        
        pos = adsorbate_atoms.get_positions()
        # 验证显示 Top atom 是 N/S，说明确实需要翻转
        rotations = [{'axis': 'x', 'angle': 180}]

    elif formula in ['CH3SH', 'CH3CH2SH']:
        # 硫醇 (Thiols)
        # 验证结果: Z-span ~1.7, H在下。
        # 用户要求: "S端吸附"
        # 类似醇/胺，S-down。
        if 'S' in symbols:
            s_idx = symbols.index('S')
            mol_index = s_idx
            pos = adsorbate_atoms.get_positions()
            if pos[s_idx, 2] > np.mean(pos[:, 2]):
                  rotations = [{'axis': 'x', 'angle': 180}]

    elif formula in ['CN', 'HCN', 'CH3CN']:
        # 腈类 (Nitriles)
        # 验证结果: CN(C-down), HCN(H-down), CH3CN(H-down)
        # 期望: N 端朝下 (N-M键) 或 Side-on (pi键)。
        # 对于 CN (氰基)，通常 C 端结合 (C-M) 或 N 端? CN- 类似 CO。
        # 验证显示 CN 是 C-down (Bottom: C)。
        # 对于 HCN, CH3CN，H在最下。需要翻转。
        # 简单逻辑: 识别 N 为锚点。如果是 HCN/CH3CN，确保 N 朝下。
        # 注意: CN 通常是 C 端吸附更强 (类似 CO)，但也可能 N 端。
        # 默认设定: HCN/CH3CN 用 N 端吸附 (孤对电子)。
        # CN 自由基: 暂定 C 端 (与 CO 一致)。
        if formula == 'CN':
            if 'C' in symbols: mol_index = symbols.index('C')
        else:
            if 'N' in symbols:
                n_idx = symbols.index('N')
                mol_index = n_idx
                pos = adsorbate_atoms.get_positions()
                if pos[n_idx, 2] > np.mean(pos[:, 2]):
                    rotations = [{'axis': 'x', 'angle': 180}]

    elif formula in ['H2CO', 'CH3CHO', 'CH3COCH3']:
        # 醛/酮 (Formaldehyde, Acetaldehyde, Acetone)
        # 验证结果: H 在下。
        # 期望: O 端朝下 (O-M, eta1) 或 C=O 平躺 (pi, eta2)。
        # 通常作为初始构型，O 端吸附或平躺皆可。
        # 这里选择 O 端朝下 (类似 CO)。
        if 'O' in symbols:
            o_idx = symbols.index('O')
            mol_index = o_idx
            pos = adsorbate_atoms.get_positions()
            if pos[o_idx, 2] > np.mean(pos[:, 2]):
                rotations = [{'axis': 'x', 'angle': 180}]

    elif formula in ['SO2', 'NO2', 'O3']:
        # 三原子分子
        # 验证结果: O 在下。
        # 期望: SO2 通常 S 端朝下或 O,O-朝下。
        # NO2 通常 N,O-chelate 或 O,O-chelate。
        # O3 类似。
        # 简单处理: S/N 端朝下? 
        # SO2 验证显示 O 在下。可能默认是 V 型开口向下。
        # 保持默认或指定中心原子为锚点。
        center_symbol = 'S' if 'S' in symbols else ('N' if 'N' in symbols else None)
        if center_symbol:
            idx = symbols.index(center_symbol)
            mol_index = idx
            # 如果希望中心原子在下 (S-down)，可能需要翻转。
            # SO2 (Bottom: O)，说明 S 在上。翻转!
            pos = adsorbate_atoms.get_positions()
            if pos[idx, 2] > np.mean(pos[:, 2]):
                 rotations = [{'axis': 'x', 'angle': 180}]

    elif formula in ['PH3']:
        # 磷化氢
        # 验证结果: H 在下。
        # 期望: P 端朝下 (类似 NH3)。
        if 'P' in symbols:
            p_idx = symbols.index('P')
            mol_index = p_idx
            rotations = [{'axis': 'x', 'angle': 180}]

    elif formula in ['HF', 'HCl']:
        # 酸/卤化氢
        # 验证结果: H 在下。
        # 期望: F/Cl 端朝下 (H-up) 或解离前驱态。
        # 翻转。
        target_symbol = 'F' if 'F' in symbols else 'Cl'
        if target_symbol in symbols:
            idx = symbols.index(target_symbol)
            mol_index = idx
            rotations = [{'axis': 'x', 'angle': 180}]

    elif formula in ['F2', 'Cl2']:
        # 卤素双原子
        # 验证结果: 垂直。
        # 期望: 平躺 (解离前驱)。
        rotations = [{'axis': 'y', 'angle': 90}]
     
     # --- 原有逻辑 ---
    elif formula == 'CO':
        # 平行吸附（物理吸附或弱化学吸附）。
        # 线性分子，ASE默认可能沿Z轴。
        # 旋转90度使其平躺。
        rotations = [{'axis': 'y', 'angle': 90}]
        if 'C' in symbols:
            mol_index = symbols.index('C')

    elif formula == 'CH4':
        # C端朝下（C-H键活化前驱态或物理吸附）。
        # ASE构建的CH4：C在原点，H呈四面体分布。
        # 我们希望三个H在上方，一个H在下方指向表面（或者3个H在下方？）
        # 通常C-H活化是C靠近表面，H指向远离表面或者C-H键平行。
        # 最简单的“C-down”构型是3个H向上，1个H垂直向下？
        # ASE默认：C(0,0,0), H(0.6,0.6,0.6)等。
        # 让我们尝试旋转使得3个H尽可能向上。
        # 简单起见，保持ASE默认，通常C是几何中心。
        # 如果需要更精细控制（例如C-H键垂直指向表面），需要具体坐标分析。
        # 既然验证结果显示是垂直的且范围较大，说明有H在上下方。
        # 暂时指定C为锚点。
        if 'C' in symbols:
            mol_index = symbols.index('C')
            
    elif formula == 'OH':
        # O端朝下，H端朝上。
        # 类似CO，垂直。
        # ASE构建的OH：O(0,0,0), H(0,0,0.97) -> 已经在Z轴且H在上方
        # 或者 O(0,0,0.1), H(0,0,-0.8)?
        # 验证结果显示 "Anchor O at bottom: False"，说明默认可能O在上方。
        # 检查Z坐标
        pos = adsorbate_atoms.get_positions()
        if 'O' in symbols and 'H' in symbols:
            o_idx = symbols.index('O')
            h_idx = symbols.index('H')
            if pos[o_idx, 2] > pos[h_idx, 2]:
                # O在H上方，翻转180度
                rotations = [{'axis': 'x', 'angle': 180}]
            mol_index = o_idx
        
    # 应用旋转
    for rot in rotations:
        adsorbate_atoms.rotate(rot['angle'], rot['axis'])
        
    return adsorbate_atoms, mol_index



def get_adsorption_sites(slab):
    """
    使用Pymatgen分析slab上的吸附位点。
    尝试区分(111)类表面上的fcc和hcp中空位点。
    
    Args:
        slab (Atoms): slab结构。
        
    Returns:
        dict: 按类型分类的位点字典。
              例如：{'ontop': [...], 'bridge': ..., 'fcc': ..., 'hcp': ...}
    """
    try:
        struct = AseAtomsAdaptor.get_structure(slab)
        asf = AdsorbateSiteFinder(struct)
        # no_obtuse_hollow=False is required to find hollow sites on square/rectangular lattices like (001)/(110)
        # symm_reduce=0 ensures we get all equivalent sites, so we can pick the one closest to the center later
        sites = asf.find_adsorption_sites(no_obtuse_hollow=False, symm_reduce=0)
        
        # 增强的中空位点分类
        # 仅针对六方/三角晶格（如FCC 111）进行FCC/HCP区分
        # 通过检查晶胞角度Gamma来判断
        cell = slab.get_cell()
        a = cell[0]
        b = cell[1]
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a > 1e-3 and norm_b > 1e-3:
            cos_gamma = np.dot(a, b) / (norm_a * norm_b)
            # Gamma ~ 60 or 120 degrees -> cos ~ 0.5 or -0.5
            is_hexagonal = abs(abs(cos_gamma) - 0.5) < 0.05
        else:
            is_hexagonal = False

        if is_hexagonal and 'hollow' in sites and len(sites['hollow']) > 0:
            # 尝试区分fcc与hcp
            # 策略：HCP位点直接位于第二层原子的正上方。
            # FCC位点位于第二层中空的正上方（第三层原子的正上方）。
            
            # 1. 基于Z坐标识别层
            coords = struct.cart_coords
            z_coords = coords[:, 2]
            # 聚类Z坐标以查找层
            z_layers = []
            sorted_z = np.sort(np.unique(z_coords.round(decimals=3)))
            # 按层分组原子（顶层是sorted_z中的最后一个）
            if len(sorted_z) >= 2:
                top_z = sorted_z[-1]
                sub_z = sorted_z[-2]
                
                # 获取第二层（次表面）原子
                # 需要考虑XY平面的PBC进行距离检查
                
                # 创建次表面原子索引列表
                subsurface_indices = [i for i, z in enumerate(z_coords) if abs(z - sub_z) < 0.5]
                
                fcc_sites = []
                hcp_sites = []
                
                for site in sites['hollow']:
                    # 检查XY平面中到最近次表面原子的距离
                    
                    is_hcp = False
                    site_x, site_y = site[0], site[1]
                    
                    # 检查所有次表面原子
                    for idx in subsurface_indices:
                        atom_x, atom_y = coords[idx][0], coords[idx][1]
                        
                        dist_sq = (site_x - atom_x)**2 + (site_y - atom_y)**2
                        # 如果简单距离很小，则是匹配。
                        if dist_sq < 1.0: # 1埃的阈值平方
                             is_hcp = True
                             break
                        
                        # 处理PBC
                    
                    if is_hcp:
                        hcp_sites.append(site)
                    else:
                        # 再次检查是否匹配PBC？
                        # 使用分数坐标差进行精细检查
                        f_site = struct.lattice.get_fractional_coords(site)
                        match_found = False
                        for idx in subsurface_indices:
                            f_atom = struct.frac_coords[idx]
                            diff = f_site - f_atom
                            # 取整以处理PBC
                            diff_pbc = diff - np.round(diff)
                            # 仅检查XY距离
                            # 转回笛卡尔向量
                            cart_diff = struct.lattice.get_cartesian_coords(diff_pbc)
                            xy_dist = np.sqrt(cart_diff[0]**2 + cart_diff[1]**2)
                            
                            if xy_dist < 0.5: # 阈值
                                match_found = True
                                break
                        
                        if match_found:
                            hcp_sites.append(site)
                        else:
                            fcc_sites.append(site)
                            
                # 更新位点字典
                if fcc_sites:
                    sites['fcc'] = fcc_sites
                if hcp_sites:
                    sites['hcp'] = hcp_sites
                    
        return sites
    except Exception as e:
        raise RuntimeError(f"使用Pymatgen分析表面位点失败: {e}")

def sort_sites_by_center(slab, sites, max_sites=None):
    """
    根据吸附位点到晶胞中心的XY平面距离对位点进行排序。
    
    Args:
        slab (Atoms): slab结构对象。
        sites (dict): get_adsorption_sites返回的位点字典 {type: [coords, ...]}.
        max_sites (int, optional): 每种类型最多保留的位点数。默认为None, 表示保留所有。如果设置为1，则每种类型只保留距离中心最近的一个位点。
        
    Returns:
        dict: 排序后的位点字典。
              结构为 {type: [{'coord': np.array, 'distance': float}, ...]}
    """
    sorted_sites = {}
    
    # Calculate center of the cell in XY plane
    cell = slab.get_cell()
    # cell[0] is vector a, cell[1] is vector b
    center_point = (cell[0] + cell[1]) / 2.0
    center_xy = center_point[:2]
    
    for site_type, coords_list in sites.items():
        if not coords_list:
            continue
            
        site_info_list = []
        for coord in coords_list:
            coord_xy = np.array(coord[:2])
            dist = np.linalg.norm(coord_xy - center_xy)
            site_info_list.append({
                'coord': np.array(coord),
                'distance': dist
            })
            
        # Sort by distance
        site_info_list.sort(key=lambda x: x['distance'])
        
        # Trim list
        if max_sites is not None:
            # 如果max_sites为1，我们实际上在做一个非常具体的选择：
            # "同类位点是等价的，只推荐最靠近中心的一个"
            site_info_list = site_info_list[:max_sites]
            
        sorted_sites[site_type] = site_info_list
        
    return sorted_sites
