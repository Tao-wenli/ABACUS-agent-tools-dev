"""
ABACUS计算环境设置模块

该模块提供ABACUS计算环境配置功能，包括设置MPI、OMP和GPU计算参数，以及设置计算用的赝势和轨道。
"""

import os

ABACUS_ROOTDIR = "/opt/sidereus/abacus"
ABACUS_CORES_PER_GPU = 6

def setting_abacus_calc_env(n_cpu=6, n_gpu=0, mpi_mode=1):
    """
    设置ABACUS以及相关软件(e.g.: PyATB)的计算环境变量，用于检查和配置计算资源，并配合abacus-agent-tools的内置run_abacus和运行命令。
    Args:
        n_cpu (int, optional): CPU核数，用于CPU并行的资源总量，默认值为6。
        n_gpu (int, optional): GPU卡数，允许取值0/1/4/8，默认值为0。
        mpi_mode (int, optional): 并行模式，Literal[0,1]，默认值为1。1表示启用MPI并行，0表示仅启用OpenMP并行。
    Raises:
        ValueError: 当n_gpu不在{0,1,4,8}集合或mpi_mode不在{0,1}或n_cpu<1时。
    """
    # ABACUS_SETUP = f"{ABACUS_ROOTDIR}/abacus_setup.sh"
    # SETUP SOURCE将放在.singularity/envs/90-environment.sh中
    abacus_running_command = "abacus"
    pyatb_running_command = "pyatb"
    bader_running_command = "bader"
    os.environ["ABACUSAGENT_SUBMIT_TYPE"] = "sidereus"
    if n_gpu not in (0, 1, 4, 8):
        raise ValueError("n_gpu参数仅支持0、1、4、8")
    if mpi_mode not in (0, 1):
        raise ValueError("mpi_mode参数仅支持0或1")
    if n_cpu < 1:
        raise ValueError("n_cpu必须为正整数")
    
    if n_gpu != 0:
        expected_cpu = n_gpu * ABACUS_CORES_PER_GPU
        if n_cpu != expected_cpu:
            print(f"Warning: n_gpu={n_gpu}，n_cpu={n_cpu} 与期望总CPU核数={expected_cpu}不一致。将自动调整n_cpu为{max(expected_cpu, n_cpu)}")
            n_cpu = max(expected_cpu, n_cpu)

    if n_gpu == 0:
        if mpi_mode == 1:
            abacus_running_command = f"OMP_NUM_THREADS=1 mpirun -np {n_cpu} abacus"
            pyatb_running_command = f"OMP_NUM_THREADS=1 mpirun -np {n_cpu} pyatb"
            print(f"本任务中，ABACUS与PyATB将使用CPU的MPI并行(进程数={n_cpu})，OpenMP线程数=1。")
        else:
            abacus_running_command = f"OMP_NUM_THREADS={n_cpu} abacus"
            pyatb_running_command = f"OMP_NUM_THREADS={n_cpu} pyatb"
            print(f"本任务中，ABACUS与PyATB将使用CPU的OpenMP并行(线程数={n_cpu})，不使用mpirun。")
    elif n_gpu == 1:
        abacus_running_command = f"OMP_NUM_THREADS={ABACUS_CORES_PER_GPU} abacus"
        if mpi_mode == 1:
            pyatb_running_command = f"OMP_NUM_THREADS=1 mpirun -np {n_cpu} pyatb"
        else:
            pyatb_running_command = f"OMP_NUM_THREADS={n_cpu} pyatb"
        print(f"本任务中，ABACUS将使用单卡GPU计算且不调用mpirun。")
    else:
        abacus_running_command = f"OMP_NUM_THREADS={ABACUS_CORES_PER_GPU} mpirun -np {n_gpu} abacus"
        if mpi_mode == 1:
            pyatb_running_command = f"OMP_NUM_THREADS=1 mpirun -np {n_cpu} pyatb"
            print(f"本任务中，ABACUS将使用多卡GPU并行(卡数={n_gpu})；PyATB默认使用CPU的MPI并行(进程数={n_cpu})，OpenMP线程数=1。")
        else:
            pyatb_running_command = f"OMP_NUM_THREADS={ABACUS_CORES_PER_GPU} mpirun -np {n_gpu} pyatb"
            print(f"本任务中，ABACUS将使用多卡GPU并行(卡数={n_gpu})；PyATB使用与卡数一致的MPI并行(进程数={n_gpu})并采用OMP={ABACUS_CORES_PER_GPU}的混合并行。")
    
    os.environ["ABACUS_COMMAND"] = f"{abacus_running_command}"
    os.environ["PYATB_COMMAND"] = f"{pyatb_running_command}"
    os.environ["BADER_EXE"] = f"{bader_running_command}"


def get_abacus_pporb_paths():
    """
    获取ABACUS容器内赝势库与轨道库的默认路径配置。

    该函数用于集中管理容器环境相关的路径设置，避免在业务代码中硬编码绝对路径，提升可读性与可维护性。

    Args:
        无参数。

    Raises:
        FileNotFoundError: 如果默认路径不存在或不可访问。
    """
    default_root = f"{ABACUS_ROOTDIR}/PP-ORB-2025"
    # 允许通过环境变量覆盖 (方便测试)
    pp_orb_root = os.environ.get("ABACUS_PP_ORB_ROOT", default_root)
    
    default_pp_path = os.path.join(pp_orb_root, "PP")
    default_orb_path = os.path.join(pp_orb_root, "ORB")

    # 显式存在性检查，确保错误不被静默忽略
    if not os.path.isdir(default_pp_path):
        raise FileNotFoundError(f"赝势库路径不存在：{default_pp_path}")
    if not os.path.isdir(default_orb_path):
        raise FileNotFoundError(f"轨道库路径不存在：{default_orb_path}")

    return default_pp_path, default_orb_path


def match_abacus_pp_orb(elements, pp_path, orb_path):
    """
    根据元素列表和指定路径，自动匹配 ABACUS 的赝势 (.upf/.vp) 和轨道 (.orb) 文件。
    用于生成 ase.io.write(format='abacus') 所需的 pp 和 basis 字典。

    Args:
        elements (list/set): 元素符号列表，如 ['Ce', 'O']
        pp_path (str): 赝势文件所在目录
        orb_path (str): 轨道文件所在目录

    Returns:
        tuple: (pp_dict, orb_dict) 字典格式为 {Element: Filename}
    """
    pp_dict = {}
    orb_dict = {}

    try:
        # 获取目录下所有文件，过滤出相关后缀 (忽略大小写)
        pp_files = [f for f in os.listdir(pp_path) if f.lower().endswith(('.upf', '.vp'))]
        orb_files = [f for f in os.listdir(orb_path) if f.lower().endswith('.orb')]
    except Exception as e:
        print(f"Warning: 无法读取赝势或轨道目录进行自动匹配: {e}")
        return {}, {}

    for el in elements:
        # --- 匹配赝势 (PP) ---
        # 优先级: 
        # 1. 精确匹配: {el}.upf 或 {el}.vp
        # 2. 前缀匹配: {el}[^a-z]*.upf/vp (如 Ce3+ 匹配 Ce, 但 Co 不匹配 C)
        candidates = []
        for f in pp_files:
            if f == f"{el}.upf" or f == f"{el}.vp":
                candidates.append((0, f)) # 最高优先级
            elif f.startswith(el):
                # 检查 el 后面的字符，必须不是小写字母，防止 C 匹配 Co
                suffix = f[len(el):]
                if suffix and not suffix[0].islower():
                     candidates.append((1, f))
        
        if candidates:
            candidates.sort() # 优先取 priority=0，若同级则按字母序
            pp_dict[el] = candidates[0][1]

        # --- 匹配轨道 (ORB) ---
        # 优先级同上
        candidates = []
        for f in orb_files:
            if f == f"{el}.orb":
                candidates.append((0, f))
            elif f.startswith(el):
                suffix = f[len(el):]
                if suffix and not suffix[0].islower():
                     candidates.append((1, f))
        
        if candidates:
            candidates.sort()
            orb_dict[el] = candidates[0][1]

    return pp_dict, orb_dict