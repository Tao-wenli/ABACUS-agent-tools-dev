## 基于ATP协议的智能体工具开发框架

### 基本格式

1. 继承 Tool 类并设置 calltype="python"
2. 提供详细的文档字符串，包括工具描述、参数说明和异常处理。由于这些工具通过print()方式将stdout直接返回给系统AI和用户，所以在文档字符串中不需要体现Return值。
3. 设置类属性如 DISPLAY_NAME、CONDA_ENV 等
4. 实现 call、inputShow、outputShow、summary等方法，并选择性实现 resAlloc 方法
5. 将对智能体的系统提示词写入到 config/initial_system_prompt.md中

### 细则

#### 1. 一个Tool需要继承Tool类**

实际执行过程：将Tool.__doc__告诉AI -> AI决定调用Tool -> 系统调用Tool.inputShow输出给用户看的文字
-> 系统调用Tool.call执行Tool -> 系统通过Tool.monitor监控Tool完成进度 -> 
系统通过Tool.outputShow输出给用户看的输出结果 -> 系统通过Tool.summary输出给AI看的输出结果

#### 2. 在class定义下面立即紧跟一个长字符串作为docstring，即__doc__

- 第一行为该Tool的描述
- 空一行
- 然后若干行介绍需要的参数，优先采用Google Style的参数介绍格式。同时，对于文件路径参数，需要在参数名后面添加"[PATH_REQUIRED]"，表示该参数是必需的文件路径。如：
```python
Args:
    file_path (str): [PATH_REQUIRED] 必需，文件路径
    content (str): 必需，文件内容
    mode (enum, optional): 可选，文件打开模式. 默认值为"w".
```
- 空一行
- 然后若干行介绍可能的异常情况，如：
```python
Raises:
    FileNotFoundError: 如果文件不存在
```
AI通过这些docstring了解工具的用途，所以你的docstring需要写的清晰，完整，准确，清楚。docstring中需要有明确的参数意义说明。在可行的情况下，还应该提供特定情境下的参数设置案例。Tool不会有返回值，所以docstring中不需要有Returns.

关于输入参数类型的说明：
1. 不能有bool类型，因为AI难以正确翻译bool类型的参数。如果需要表示是否开启某项功能，应该直接使用int类型表示0/1。
2. 不能有过于复杂的数据结构类型作为输入，比如原子序号列表这类List[int]。如果需要在工具间传递复杂的数据结构，应将其存储为文件后传入。

#### 3. 定义call函数

输入self, kwargs，输出一个bash运行的脚本。这部分是Tool类中最关键的工具功能部分。
kwargs与上面相同，包括"args"（AI根据__doc__生成的参数字典）、"message"（用户问题）、"files"（用户上传文件名列表）、"user"（用户名）、"taskid"（任务id）。
通过kwargs["args"]可以访问到AI根据__doc__生成的参数字典，从而可以将本工具所需的参数传入到call函数中。例如：
```python
def call(self, kwargs):
    input_file = kwargs['args'].get('input_file')
    output_file = kwargs['args'].get('output_file')
    symprec = float(kwargs['args'].get('symprec', 1e-3))
```

工具的stdout和stderr都可以被AI接收到，并输出到前台。stdout和stderr可以使用markdown渲染，建议将工具的stdout组织成美观的markdown报告格式。
可以使用kwargs["tool_data"]存储结果文件路径，供整个工具的其他部分（如outputShow, summary等）使用。kwargs["tool_data"]这些被存储的中间结果只能是字符串，并且存储大小不能超过8Mb。如果是Path类型，需要使用str()转换为字符串。你可以在kwargs["tool_data"]内存储一些输出文件路径供工具后续部分调用。
如果call函数内需要调用abacus-agent-tools依赖库的工具，需要在call函数中通过try-except机制import对应的工具类，并遵循与当前代码风格统一的错误处理机制。
如果特定工具的call结果想在后续工具中被使用，要么将结果通过stdout输出到outputShow和summary中，要么将结果输出成文件，并将文件路径输出在stdout，或存储到kwargs["tool_data"]中。

#### 4. 定义inputShow函数

输入self, **kwargs，输出一个在工具调研用前给用户显示的字符串，用于告知用户所调用工具的信息（可以使用markdown渲染）
kwargs为参数，包括"args"（AI根据__doc__生成的参数字典）、"message"（用户问题）、"files"（用户上传文件名列表）、"user"（用户名）、"taskid"（任务id）
如果不定义，将会自动根据call函数生成一段类Linux终端的内容

#### 5. 定义outputShow函数

输入self, kwargs，输出一个给用户（而不是系统AI）显示的字符串，用于告知用户工具调用结果信息(可以使用markdown渲染)和一个给用户查看与下载的文件列表(files)
kwargs与上面相同，额外添加了"stdout"、"stderr"、"exitcode"三个参数
如果不定义，将会自动输出kwargs["stdout"] + "\n" + kwargs["stderr"], []
一般来说，可遵照如下方式定义：
```python
    def outputShow(self, kwargs):
        files = []
        tool_data = kwargs.get('tool_data', {})
        path = tool_data.get('some_path_key')
        if path and os.path.exists(path):
            files.append(path)
        return f"{kwargs['stdout']}", files
```

#### 6. 定义summary函数

输入self, kwargs，输出一个给系统AI显示的字符串，用于让系统AI该任务的执行情况进行总结。
kwargs与上面相同，额外添加了"stdout"、"stderr"、"exitcode"三个参数
如果不定义，将会自动输出kwargs["stdout"] + "\n" + kwargs["stderr"]
一般来说，可以定义`report = "stdout: " + kwargs["stdout"] + "\n" + "stderr: " + kwargs["stderr"] + "\n",`
然后通过编辑return的信息，给report的前后添加更多给AI的工具使用情况报告内容与后续指示，比如，对于某个执行中间单元任务的L1工具：
```python
return f"ABACUS计算任务执行情况：{report}，请总结任务完成情况，提炼展示关键信息，并与用户进行对话沟通下一步细节！"
```
对于某个执行整套计算工作流（比如弹性常量计算）的L2工具：
```python
return f"ABACUS计算任务执行情况：{report}，请你总结任务完成情况，提炼展示关键信息，提醒用户查看弹性常量计算结果，并询问用户是否还有其他计算任务需求。"
```

#### 7. 定义resAlloc函数（选做）

若工具使用了ABACUS软件开展计算，则需要定义resAlloc函数，用于根据计算需求调度计算资源。该函数的一般写法如下：

```python
    def resAlloc(self, kwargs):
        n_cpu = kwargs['args'].get('n_cpu', self.CPU)
        n_gpu = kwargs['args'].get('n_gpu', self.GPU)
        mem_per_cpu = kwargs['args'].get('mem_per_cpu', self.MEM_PER_CPU)
        partition = kwargs['args'].get('partition', self.PARTITION)
        
        kwargs['tip'] = f"Hardware: {n_cpu} CPU，{n_gpu} GPU, {mem_per_cpu} MB MEM each CPU。"
        
        return {
            "CPU": n_cpu,
            "MEM_PER_CPU": mem_per_cpu,
            "GPU": n_gpu,
            "PARTITION": partition
        }
```

同时需要在docstring中添加n_cpu和n_gpu参数，供用户调用。目前，暂不开放用户编辑partition参数和mem_per_cpu参数，但保留相关的接口。

此外，在call函数中，需要通过utils.env_setting.setting_abacus_calc_env函数将计算资源参数传递给ABACUS计算环境：
```python
        n_cpu = kwargs['args'].get('n_cpu', self.CPU)
        n_gpu = kwargs['args'].get('n_gpu', self.GPU)
        mpi_mode = kwargs['args'].get('mpi_mode', 1)
        setting_abacus_calc_env(n_cpu=n_cpu, n_gpu=n_gpu, mpi_mode=mpi_mode)
```
注意，call函数中获取参数时，应使用`self.CPU`和`self.GPU`作为默认值，以确保与`resAlloc`中的逻辑一致。

#### 8. 定义monitor函数（选做）

输入self, process, kwargs，无输出
process为进程结构体，kwargs与上面相同
用来监控进度，改变kwargs["PIPELINE"] = 1来告诉完成了任务，改变kwargs["PROCESS"]的值来提示任务进度, 比如0.5表示完成了一半
如果不定义，将会自动按照进程结束来填写kwargs["PIPELINE"]，kwargs["PROCESS"]始终为0

### 开发注意

开发AI会基于打包好的技能文件 `.trae/skills/ATP-dev-tools/SKILL.md` 开展基于ATP协议的智能体工具开发。
本文档记录ATP协议开发框架，技能文件记录了具体的开发规范和示例代码。