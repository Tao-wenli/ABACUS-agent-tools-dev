from adam_community.tool import Tool
import os
import pathlib
import re
import shutil


def _resolve_local_path(value: str) -> pathlib.Path:
    path = pathlib.Path(value)
    if path.is_absolute():
        path = pathlib.Path(os.path.relpath(str(path), os.getcwd()))
    return path


def _ensure_parent_dir(path: pathlib.Path) -> None:
    directory = path.parent
    if not directory.exists():
        os.makedirs(directory)
        print("Creating directory {}...".format(str(directory)))


def _normalize_text_mode(value, default: str = "w") -> str:
    mode = default if value is None else str(value).strip()
    if not mode:
        mode = default
    allowed = {"w", "a", "x", "w+", "a+", "x+"}
    if mode not in allowed:
        raise ValueError(f"Invalid mode {mode!r}. text file tools only support {sorted(allowed)}")
    return mode



class return_user_files(Tool, calltype="python"):
    """返回用户指定的文件。按用户需求，返回指定的文件列表。在返回文件后一般会结束函数调用。
    
    Args:
        files (list[str]): [PATH_REQUIRED] 必需。 要返回给用户的文件路径列表。
        
    Examples:
        >>> # 返回单个文件
        >>> return_user_files(
        ...     files=["output.txt"]
        ... )
        
        >>> # 返回多个文件
        >>> return_user_files(
        ...     files=["results/data.csv", "plots/figure.png", "report.md"]
        ... )
    """
    DESCRIPTION = "返回用户指定的一个或多个文件，通常用于在任务结束时把结果文件交还给用户。"
    DISPLAY_NAME = "文件返回工具"
    SIF = "adam-base:1.0.0"
    LEVEL = 0
    def call(self, kwargs):
        print("任务母目录：" + os.getcwd())
        rel_files = []
        for file in kwargs['args']['files']:
            file = pathlib.Path(file)
            if file.is_absolute():
                file = pathlib.Path(os.path.relpath(str(file), os.getcwd()))
            
            if not file.exists():
                raise ValueError("File {} not exists".format(str(file)))
            rel_files.append(str(file))
        
        print("Return " + ",".join(rel_files))
    
    def inputShow(self, **kwargs):
        return "Return files {} to user".format(",".join(kwargs['args']['files']))
    
    def outputShow(self, kwargs):
        return kwargs["stdout"] + "\n" + kwargs["stderr"], [x.strip() for x in kwargs["stdout"].replace("Return ", "").split(",")]
    
class copy_file(Tool, calltype="python"):
    """复制文件到指定位置。将源文件复制到目标路径，支持相对路径和绝对路径。
    
    Args:
        source (str): [PATH_REQUIRED] 必需。 源文件路径。
        target (str): 必需。目标文件路径。
        
    Examples:
        >>> # 复制文件到新位置
        >>> copy_file(
        ...     source="data.txt",
        ...     target="backup/data_copy.txt"
        ... )
        
        >>> # 复制文件并保持相同文件名
        >>> copy_file(
        ...     source="results/figure.png",
        ...     target="report/figure.png"
        ... )
    """
    DESCRIPTION = "复制文件到指定位置，支持相对路径和绝对路径。"
    DISPLAY_NAME = "文件复制工具"
    SIF = "adam-base:1.0.0"
    LEVEL = 0
    def call(self, kwargs):
        print("任务母目录：" + os.getcwd())
        source = _resolve_local_path(kwargs['args']['source'])
        target = _resolve_local_path(kwargs['args']['target'])
        _ensure_parent_dir(target)

        shutil.copyfile(source, target)
        print("Successfully copy file {} to {}".format(str(source), str(target)))
    
    def inputShow(self, **kwargs):
        return "Copy file {} to file {}".format(kwargs['args']['source'], kwargs['args']['target'])
    
    def outputShow(self, kwargs):
        return kwargs["stdout"] + "\n" + kwargs["stderr"], [kwargs['args']['target']]

class text_file_saver(Tool, calltype="python"):
    """
    将字符串内容保存到文本文件。此工具用于将文本内容写入指定文件，支持覆盖写入和追加写入两种模式。
    
    Args:
        file_path (str): 必需，目标文件路径。
        content (str): 必需，要写入的文本内容。
        mode (str, optional): 文件打开模式，可选值为 "w"(覆盖写入) 或 "a"(追加写入)。默认为 "w"。
        
    Examples:
        >>> # 创建新文件
        >>> text_file_saver(
        ...     file_path="output.txt",
        ...     content="这是文件内容",
        ...     mode="w"
        ... )
        
        >>> # 追加内容到现有文件
        >>> text_file_saver(
        ...     file_path="log.txt",
        ...     content="新的日志条目",
        ...     mode="a"
        ... )
    """
    DESCRIPTION = "将文本内容写入指定文件，支持覆盖写入和追加写入。"
    DISPLAY_NAME = "文本文件保存工具"
    SIF = "adam-base:1.0.0"
    LEVEL = 0
    def call(self, kwargs):
        print("任务母目录：" + os.getcwd())
        file_path = _resolve_local_path(kwargs['args']['file_path'])
        _ensure_parent_dir(file_path)
        mode = _normalize_text_mode(kwargs['args'].get('mode'), default='w')
        content = kwargs['args'].get('content', '')

        with open(file_path, mode, encoding='utf-8') as f:
            f.write(content)
            print("Successfully write to {} with mode {}".format(str(file_path), mode))
    
    def inputShow(self, **kwargs):
        return "Save to file {}".format(kwargs['args']['file_path'])
    
    def outputShow(self, kwargs):
        return kwargs["stdout"] + "\n" + kwargs["stderr"], [kwargs['args']['file_path']]
    
class text_file_reader(Tool, calltype="python"):
    """读取文本文件内容。此工具用于读取指定文本文件的内容，可以选择读取整个文件或指定行范围。当内容过长时会显示省略提示。
    
    Args:
        file_path (str): [PATH_REQUIRED] 必需。 要读取的文件路径。
        read_range (list[int], optional): 可选，读取文件的行范围，格式为[start, end]。
            start表示起始行（从0开始），end表示结束行（不包含）。
            如果指定[start, -1]则读取从start行到文件末尾的内容。
            如果不指定则读取整个文件。
        
    Examples:
        >>> # 读取整个文件
        >>> text_file_reader(
        ...     file_path="input.txt"
        ... )
        
        >>> # 读取指定范围的行
        >>> text_file_reader(
        ...     file_path="log.txt",
        ...     read_range=[10, 20]
        ... )
        
        >>> # 读取从第5行到文件末尾
        >>> text_file_reader(
        ...     file_path="data.csv",
        ...     read_range=[5, -1]
        ... )
    """
    DESCRIPTION = "读取文本文件全部内容或指定行范围的内容。"
    DISPLAY_NAME = "文本文件读取工具"
    SIF = "adam-base:1.0.0"
    LEVEL = 0
    def call(self, kwargs):
        print("任务母目录：" + os.getcwd())
        file_path = _resolve_local_path(kwargs['args']['file_path'])

        with open(file_path, encoding='utf-8', errors='ignore') as f:
            if "read_range" not in kwargs['args'] or len(kwargs['args']['read_range']) == 0:
                print(f.read())
            else:
                if len(kwargs['args']['read_range']) != 2:
                    raise ValueError("Invalid read range {}".format(kwargs['args']['read_range']))
                if int(kwargs['args']['read_range'][1]) == -1:
                    print("\n".join(f.readlines()[int(kwargs['args']['read_range'][0]):]))
                else:
                    if int(kwargs['args']['read_range'][0]) >= int(kwargs['args']['read_range'][1]):
                        raise ValueError("Invalid read range {}".format(kwargs['args']['read_range']))
                    print("\n".join(f.readlines()[int(kwargs['args']['read_range'][0]):int(kwargs['args']['read_range'][1])]))
    
    def inputShow(self, **kwargs):
        if "read_range" in kwargs['args'] and (len(kwargs['args']['read_range']) == 2):
            return "Read file {} from line {} to line {}".format(kwargs['args']['file_path'], kwargs['args']['read_range'][0], kwargs['args']['read_range'][1])
        else:
            return "Read file {}".format(kwargs['args']['file_path'])

class text_file_insert_editor(Tool, calltype="python"):
    """
    文本文件中的指定位置插入内容。此工具用于在文本文件的指定行位置插入新的内容。插入操作会在指定行号处添加内容，原有内容会被保留并向后移动。
    
    Args:
        file_path (str): [PATH_REQUIRED] 必需。 要编辑的文件路径。
        content (str): 必需，要插入的内容。
        line_number (int): 必需，插入内容的行号位置（从0开始计数）。
            如果行号超出文件行数范围，将会抛出错误。
    """
    DESCRIPTION = "在文本文件指定行号处插入内容。"
    DISPLAY_NAME = "文本行插入工具"
    SIF = "adam-base:1.0.0"
    LEVEL = 0
    def call(self, kwargs):
        print("任务母目录：" + os.getcwd())
        file_path = _resolve_local_path(kwargs['args']['file_path'])

        with open(file_path, "r", encoding='utf-8', errors='ignore') as f:
            lines = f.readlines()

        if kwargs['args']['line_number'] < 0 or kwargs['args']['line_number'] > len(lines):
            raise ValueError("Invalid line number {}".format(kwargs['args']['line_number']))
        lines.insert(kwargs['args']['line_number'], kwargs['args']['content'])
        
        with open(file_path, "w", encoding="utf-8") as f:
            f.writelines(lines)
            print("Successfully write to {}".format(str(file_path)))
    
    def inputShow(self, **kwargs):
        return "Insert into file {} at line {}".format(kwargs['args']['file_path'], kwargs['args']['line_number'])

    def outputShow(self, kwargs):
        return kwargs["stdout"] + "\n" + kwargs["stderr"], [kwargs['args']['file_path']]

class text_file_replace_string_editor(Tool, calltype="python"):
    """替换文本文件中的字符串。此工具用于在文本文件中查找指定的字符串并替换为新的字符串。替换操作会影响文件中所有匹配的字符串。
    
    Args:
        file_path (str): [PATH_REQUIRED] 必需。 要编辑的文件路径。
        old_string (str): 必需，需要被替换的字符串。
        new_string (str): 必需，替换后的新字符串。
    
    Examples:
        >>> # 替换配置文件中的API密钥
        >>> text_file_replace_string_editor(
        ...     file_path="config.ini",
        ...     old_string="API_KEY=old_key",
        ...     new_string="API_KEY=new_key"
        ... )
        
        >>> # 更新Python脚本中的导入语句
        >>> text_file_replace_string_editor(
        ...     file_path="script.py",
        ...     old_string="import numpy",
        ...     new_string="import numpy as np"
        ... )
    """
    DESCRIPTION = "在文本文件中替换指定字符串并保存。"
    DISPLAY_NAME = "文本替换工具"
    SIF = "adam-base:1.0.0"
    LEVEL = 0
    def call(self, kwargs):
        print("任务母目录：" + os.getcwd())
        file_path = _resolve_local_path(kwargs['args']['file_path'])

        with open(file_path, "r", encoding='utf-8', errors='ignore') as f:
            content = f.read()
        
        content = content.replace(kwargs['args']['old_string'], kwargs['args']['new_string'])
        
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content)
            print("Successfully write to {}".format(str(file_path)))
    
    def inputShow(self, **kwargs):
        return "Replace in file {} from {} to {}".format(kwargs['args']['file_path'], kwargs['args']['old_string'], kwargs['args']['new_string'])

    def outputShow(self, kwargs):
        return kwargs["stdout"] + "\n" + kwargs["stderr"], [kwargs['args']['file_path']]
    
class text_file_find_re(Tool, calltype="python"):
    """
    在文本文件中使用正则表达式查找匹配的行。该工具使用正则表达式在指定文件中搜索匹配的行，并返回匹配结果。支持限制最大匹配数量，适用于日志分析、代码搜索、数据提取等场景。
    
    Args:
        file_path (str): [PATH_REQUIRED] 必需。 要搜索的文件路径。支持相对路径和绝对路径。
        pattern (str): 必需，正则表达式模式。支持Python re模块的所有正则表达式语法。
        max_matches (int, optional): 可选，最大匹配数量。默认值为10，用于限制输出结果数量。
    
    Examples:
        搜索Python文件中的函数定义：
        file_path: "example.py"
        pattern: r"def\\s+\\w+\\s*\\("
        max_matches: 5
        
        查找日志文件中的错误信息：
        file_path: "app.log"
        pattern: r"ERROR.*"
        max_matches: 20
    """
    DESCRIPTION = "在文本文件中使用正则表达式查找匹配内容，并可选择保存结果。"
    DISPLAY_NAME = "文本正则查找工具"
    SIF = "adam-base:1.0.0"
    LEVEL = 0
    def call(self, kwargs):
        file_path =  pathlib.Path(kwargs['args']['file_path'])
        if file_path.is_absolute():
            file_path = pathlib.Path(os.path.relpath(kwargs['args']['file_path'], os.getcwd()))

        with open(file_path, "r") as f:
            content = f.read()

        pattern = re.compile(kwargs['args']['pattern'])
        matched = pattern.findall(content)
        matched_lines = []
        for item in matched:
            if isinstance(item, tuple):
                matched_lines.append("\t".join(str(part) for part in item))
            else:
                matched_lines.append(str(item))

        if "save_path" in kwargs['args'] and kwargs['args']['save_path']:
            save_path =  pathlib.Path(kwargs['args']['save_path'])
            if save_path.is_absolute():
                save_path = pathlib.Path(os.path.relpath(kwargs['args']['save_path'], os.getcwd()))
            with open(save_path, "w") as f:
                f.write("\n".join(matched_lines))
                print("Successfully write to {}".format(str(save_path)))
        else:
            print("\n".join(matched_lines))
    
    def inputShow(self, **kwargs):
        if "save_path" in kwargs['args'] and kwargs['args']['save_path']:
            return "Find in file {} with pattern {} and save to {}".format(kwargs['args']['file_path'], kwargs['args']['pattern'], kwargs['args']['save_path'])
        else:
            return "Find in file {} with pattern {}".format(kwargs['args']['file_path'], kwargs['args']['pattern'])
    
    def outputShow(self, kwargs):
        if "save_path" in kwargs['args'] and kwargs['args']['save_path']:
            return kwargs["stdout"] + "\n" + kwargs["stderr"], [kwargs['args']['save_path']]
        else:
            return kwargs["stdout"] + "\n" + kwargs["stderr"], []
    
class text_file_re_grepper(Tool, calltype="python"):
    """
    在文本文件中使用正则表达式进行高级搜索，类似grep命令。该工具提供类似Unix grep命令的功能，支持正则表达式搜索、上下文显示、大小写忽略等高级选项。适用于复杂的文本搜索和分析任务，特别是需要查看匹配行周围上下文的场景。
    
    Args:
        file_path (str): [PATH_REQUIRED] 必需。 要搜索的文件路径。支持相对路径和绝对路径。
        pattern (str): 必需，正则表达式模式。支持Python re模块的所有正则表达式语法。
        context_lines (int, optional): 可选，显示匹配行前后的上下文行数。默认值为0，
            设置为正数时会显示匹配行前后指定行数的内容。
    
    Examples:
        搜索配置文件中的特定设置并显示上下文：
        file_path: "config.ini"
        pattern: r"database.*host"
        context_lines: 2
        
        在代码文件中查找TODO注释：
        file_path: "main.py"
        pattern: r"#.*TODO.*"
        context_lines: 1
    """
    DESCRIPTION = "按正则表达式匹配文本文件中的行，并可输出或保存匹配结果。"
    DISPLAY_NAME = "文本行匹配工具"
    SIF = "adam-base:1.0.0"
    LEVEL = 0
    def call(self, kwargs):
        file_path = _resolve_local_path(kwargs['args']['file_path'])

        with open(file_path, "r", encoding='utf-8', errors='ignore') as f:
            lines = f.readlines()

        pattern = re.compile(kwargs['args']['pattern'])
        matched_lines = [line for line in lines if pattern.match(line)]

        if "save_path" in kwargs['args'] and kwargs['args']['save_path']:
            save_path =  pathlib.Path(kwargs['args']['save_path'])
            if save_path.is_absolute():
                save_path = pathlib.Path(os.path.relpath(kwargs['args']['save_path'], os.getcwd()))
            with open(save_path, "w") as f:
                f.writelines(matched_lines)
                print("Successfully write to {}".format(str(save_path)))
        else:
            print("\n".join(matched_lines))
        
    def inputShow(self, **kwargs):
        if "save_path" in kwargs['args'] and kwargs['args']['save_path']:
            return "Grep in file {} with pattern {} and save to {}".format(kwargs['args']['file_path'], kwargs['args']['pattern'], kwargs['args']['save_path'])
        else:
            return "Grep in file {} with pattern {}".format(kwargs['args']['file_path'], kwargs['args']['pattern'])
    
    def outputShow(self, kwargs):
        if "save_path" in kwargs['args'] and kwargs['args']['save_path']:
            return kwargs["stdout"] + "\n" + kwargs["stderr"], [kwargs['args']['save_path']]
        else:
            return kwargs["stdout"] + "\n" + kwargs["stderr"], []
