from adam_community.tool import Tool
from adam_community.util import runCmd


class network_bash_runner(Tool):
    """运行需要网络连接的bash命令。
    
    此工具用于执行需要网络访问的bash命令，如wget、curl等网络请求工具。
    
    Args:
        command (str): 必需，需要运行的bash命令。应为有效的bash语法。
        
    Examples:
        >>> # 下载文件示例
        >>> network_bash_runner(
        ...     command="wget https://example.com/data.txt -O downloaded_data.txt"
        ... )
        
        >>> # 使用curl获取API数据
        >>> network_bash_runner(
        ...     command="curl -X GET https://api.example.com/v1/data"
        ... )
    """
    DISPLAY_NAME = "联网命令执行器"
    NETWORK = True 
    SIF = "adam-base:1.0.0"
    LEVEL = 0
    def call(self, kwargs):
        return runCmd(kwargs['args']['command'])

class bare_bash_runner(Tool):
    """运行不需要网络连接的bash命令。
    
    此工具用于执行本地bash命令，不需要网络访问。
    
    Args:
        command (str): 必需，需要运行的bash命令。应为有效的bash语法。
        
    Examples:
        >>> # 列出当前目录文件
        >>> bare_bash_runner(
        ...     command="ls -la"
        ... )
        
        >>> # 创建新目录
        >>> bare_bash_runner(
        ...     command="mkdir -p new_directory/subdirectory"
        ... )
    """
    DISPLAY_NAME = "本地命令执行器"
    SIF = "adam-base:1.0.0"
    LEVEL = 0
    def call(self, kwargs):
        return runCmd(kwargs['args']['command'])
