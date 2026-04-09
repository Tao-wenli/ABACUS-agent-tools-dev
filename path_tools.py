from adam_community.tool import Tool
import os
from pathlib import Path
from utils.path_registry import read_path_records

class path_retrieval(Tool, calltype="python"):
    """
    路径检索 L2 工具。
    当出现 `FileNotFoundError`，因为找不到路径导致报错时，或出现路径幻觉时，**必须**调用此工具，解析路径登记文件 paths.jsonl ,
    根据筛选条件获取各个工具记录的文件路径。从而修正你的认知。一般来说，直接获取最近的3条记录（无需额外筛选条件）即可了解当前任务的基本情况。
    
    Args:
        tool_name (str, optional): 可选，默认值为 None，代表不做限制。筛选特定的工具类名（如 "abacus_worker_relax"）。忽略大小写。
        task_id (str, optional): 可选，默认值为 None，代表不做限制。筛选特定的任务ID。若为空，则忽略该条件（返回所有历史记录）。
        path_type (Literal["inputs_dir", "work_dir", "outputs_dir"], optional): 可选，默认值为 None，代表不做限制。筛选特定的路径类型 ("inputs_dir" | "work_dir" | "outputs_dir")。忽略大小写。
        note (str, optional): 可选，默认值为 None，代表不做限制。筛选包含特定备注内容的记录，支持分词匹配（所有关键词都必须存在），忽略大小写。
        last_n (int, optional): 可选，默认值为 None，代表不做限制。仅返回最近的 N 条记录。
    
    Examples:
        >>> # 获取最近的一条关于 abacus_worker_relax 的工作目录路径
        >>> path_retrieval(
        ...     tool_name="abacus_worker_relax",
        ...     path_type="work_dir",
        ...     last_n=1
        ... )
        
        >>> # 获取特定任务的所有输出目录
        >>> path_retrieval(
        ...     task_id="12345",
        ...     path_type="outputs_dir"
        ... )
    """
    DISPLAY_NAME = "路径检索工具"
    SIF = "adam-base:1.0.0"
    LEVEL = 2
    
    def call(self, kwargs):
        print(f"任务母目录：{os.getcwd()}")
        
        # 获取参数
        args = kwargs.get('args', {})
        target_tool = args.get('tool_name', None)
        target_taskid = args.get('task_id', None)
        target_type = args.get('path_type', None)
        target_note = args.get('note', None)
        last_n = args.get('last_n', None)
        
        # 类型转换
        if last_n is not None:
            try:
                last_n = int(last_n)
            except ValueError:
                last_n = None

        # 调用核心读取函数
        records = read_path_records(
            tool_name=target_tool,
            task_id=target_taskid,
            path_type=target_type,
            note=target_note,
            last_n=last_n
        )

        if not records:
            print("未找到符合条件的路径记录。")
        else:
            print(f"找到 {len(records)} 条符合条件的记录：")
            for r in records:
                # 格式化输出关键信息
                # 注意：移除旧版 key/call_index，保留 timestamp, tool, type, path, note
                print(f"[{r.get('timestamp')}] Tool: {r.get('tool')}, Type: {r.get('path_type')}, Path: {r.get('path')}, Note: {r.get('note')}")

    def inputShow(self, **kwargs):
        filters = []
        args = kwargs.get('args', {})
        if args.get('tool_name') and args['tool_name'].strip():
            filters.append(f"tool={args['tool_name']}")
        if args.get('task_id') and args['task_id'].strip():
            filters.append(f"taskid={args['task_id']}")
        if args.get('path_type') and args['path_type'].strip():
            filters.append(f"type={args['path_type']}")
        filter_str = ", ".join(filters) if filters else "no filters"
        return f"Retrieving paths with {filter_str}"

    def outputShow(self, kwargs):
        return kwargs["stdout"] + "\n" + kwargs["stderr"], []
    
    def summary(self, kwargs):
        report = kwargs["stdout"] + "\n" + kwargs["stderr"]
        return f"路径检索工具输出：执行报告：{report}。请仔细核对各个任务输出的真实文件路径。如果发现你之前假设的路径不存在，请立即根据此结果修正路径参数，并重新执行任务。"


class path_output(Tool, calltype="python"):
    """
    文件树查询 L1 工具。
    用于在任务母目录下运行类似 `tree` 的逻辑，查询当前文件系统的真实目录结构。
    当出现 `FileNotFoundError`，且路径登记 L2 工具无法获取真实路径时，调用此工具来获取真实的文件路径，从而修正你的认知。

    Args:
        path (str, optional): [PATH_REQUIRED] 可选。 指定要查看的子目录路径（相对于任务母目录）。默认为当前目录 "."。
        level (int, optional): 可选，目录树的显示深度。默认为 3。
        show_hidden (int, optional): 可选，是否显示隐藏文件（.开头）。0为不显示，1为显示。默认为 0。

    """
    DISPLAY_NAME = "文件树查询工具"
    SIF = "adam-base:1.0.0"
    LEVEL = 1

    def call(self, kwargs):
        cwd = os.getcwd()
        

        args = kwargs.get('args', {})
        target_path_str = args.get('path', '.')
        try:
            level = int(args.get('level', 3))
        except ValueError:
            level = 3
        
        show_hidden = bool(int(args.get('show_hidden', 0)))

        # 转换为 Path 对象
        target_path = Path(cwd) / target_path_str
        
        if not target_path.exists():
            print(f"Error: 路径不存在: {target_path}")
            return
            
        print(f"Directory tree of {target_path} (max depth: {level})")
        self._print_tree(target_path, level, show_hidden)

    def _print_tree(self, directory: Path, max_level: int, show_hidden: bool):
        # 打印根目录
        print(directory.name or str(directory))
        self._walk(directory, "", 1, max_level, show_hidden)

    def _walk(self, directory: Path, prefix: str, current_level: int, max_level: int, show_hidden: bool):
        if current_level > max_level:
            return

        try:
            # 排序：目录优先，然后是文件，均按字母顺序
            paths = sorted(directory.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        except PermissionError:
            print(f"{prefix}└── [Permission Denied]")
            return
        except Exception as e:
            print(f"{prefix}└── [Error: {e}]")
            return

        # 过滤隐藏文件
        if not show_hidden:
            paths = [p for p in paths if not p.name.startswith('.')]

        count = len(paths)
        for i, path in enumerate(paths):
            is_last = (i == count - 1)
            connector = "└── " if is_last else "├── "
            
            print(f"{prefix}{connector}{path.name}")
            
            if path.is_dir():
                extension = "    " if is_last else "│   "
                self._walk(path, prefix + extension, current_level + 1, max_level, show_hidden)

    def inputShow(self, **kwargs):
        args = kwargs.get('args', {})
        path = args.get('path', '.')
        level = args.get('level', 3)
        return f"正在查看文件系统结构: {path} (深度: {level})"

    def outputShow(self, kwargs):
        return kwargs["stdout"] + "\n" + kwargs["stderr"], []

    def summary(self, kwargs):
        report = "stdout: " + kwargs["stdout"] + "\n" + "stderr: " + kwargs["stderr"]
        return f"文件树获取完成。执行报告：{report}。请仔细核对各个真实文件路径。如果发现你之前假设的路径不存在，请立即根据此结果修正路径参数，并重新执行任务。"
