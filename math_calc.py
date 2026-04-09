from adam_community.tool import Tool
import numpy as np

class math_addition_calculator(Tool, calltype="python"):
    """
        进行多个运算数的加法运算

        Args:
            numbers (list[int]): 必需。运算数列表
    """
    DISPLAY_NAME = "加法运算工具"
    CONDA_ENV = 'abacus-env'
    NETWORK = False
    collection_name = "MATH"
    PARTITION = "cpu"
    LEVEL = 0
    SIF = "abacus:1.0.5"
    
    def call(self, kwargs):
        numbers = np.array(kwargs['args']['numbers'], dtype=float)
        
        try:
            if len(numbers) < 2:
                raise ValueError("运算数数量不能少于2个")
            
            result = np.sum(numbers)
            print(f"加法运算结果: {result}")
        except Exception as e:
            print(f"加法运算出错: {str(e)}")
            raise RuntimeError(f"加法运算出错: {str(e)}") from e

    def inputShow(self, **kwargs):
        numbers = kwargs['args']['numbers']
        expr = " + ".join(map(str, numbers))
        return f"执行加法运算: {expr}"

    def outputShow(self, kwargs):
        return f"{kwargs['stdout']}", []

    def summary(self, kwargs):
        report = "stdout: " + kwargs["stdout"] + "\n" + "stderr: " + kwargs["stderr"] + "\n"
        return f"加法运算运算结果：{report}"

class math_subtraction_calculator(Tool, calltype="python"):
    """
        进行多个运算数的减法运算

        Args:
            numbers (list[int]): 必需。运算数列表
    """
    DISPLAY_NAME = "减法运算工具"
    CONDA_ENV = 'abacus-env'
    NETWORK = False
    collection_name = "MATH"
    PARTITION = "cpu"
    LEVEL = 0
    SIF = "abacus:1.0.5"
    
    def call(self, kwargs):
        numbers = np.array(kwargs['args']['numbers'], dtype=float)
        
        try:
            if len(numbers) < 2:
                raise ValueError("运算数数量不能少于2个")
            
            result = numbers[0] - np.sum(numbers[1:])
            print(f"减法运算结果: {result}")
        except Exception as e:
            print(f"减法运算出错: {str(e)}")
            raise RuntimeError(f"减法运算出错: {str(e)}") from e

    def inputShow(self, **kwargs):
        numbers = kwargs['args']['numbers']
        expr = " - ".join(map(str, numbers))
        return f"执行减法运算: {expr}"

    def outputShow(self, kwargs):
        return f"{kwargs['stdout']}", []

    def summary(self, kwargs):
        report = "stdout: " + kwargs["stdout"] + "\n" + "stderr: " + kwargs["stderr"] + "\n"
        return f"减法运算运算结果：{report}"

class math_multiplication_calculator(Tool, calltype="python"):
    """
        进行多个运算数的乘法运算

        Args:
            numbers (list[int]): 必需。运算数列表
    """
    DISPLAY_NAME = "乘法运算工具"
    CONDA_ENV = 'abacus-env'
    NETWORK = False
    collection_name = "MATH"
    PARTITION = "cpu"
    LEVEL = 0
    SIF = "abacus:1.0.5"
    
    def call(self, kwargs):
        numbers = np.array(kwargs['args']['numbers'], dtype=float)
        
        try:
            if len(numbers) < 2:
                raise ValueError("运算数数量不能少于2个")
            
            result = np.prod(numbers)
            print(f"乘法运算结果: {result}")
        except Exception as e:
            print(f"乘法运算出错: {str(e)}")
            raise RuntimeError(f"乘法运算出错: {str(e)}") from e

    def inputShow(self, **kwargs):
        numbers = kwargs['args']['numbers']
        expr = " * ".join(map(str, numbers))
        return f"执行乘法运算: {expr}"

    def outputShow(self, kwargs):
        return f"{kwargs['stdout']}", []

    def summary(self, kwargs):
        report = "stdout: " + kwargs["stdout"] + "\n" + "stderr: " + kwargs["stderr"] + "\n"
        return f"乘法运算运算结果：{report}"

class math_division_calculator(Tool, calltype="python"):
    """
        进行多个运算数的除法运算

        Args:
            numbers (list[int]): 必需。运算数列表
    """
    DISPLAY_NAME = "除法运算工具"
    CONDA_ENV = 'abacus-env'
    NETWORK = False
    collection_name = "MATH"
    PARTITION = "cpu"
    LEVEL = 0
    SIF = "abacus:1.0.5"
    
    def call(self, kwargs):
        numbers = np.array(kwargs['args']['numbers'], dtype=float)
        
        try:
            if len(numbers) < 2:
                raise ValueError("运算数数量不能少于2个")
            if 0 in numbers[1:]:
                raise ZeroDivisionError("除数不能为零")
            
            result = numbers[0]
            for num in numbers[1:]:
                result /= num
            print(f"除法运算结果: {result}")
        except Exception as e:
            print(f"除法运算出错: {str(e)}")
            raise RuntimeError(f"除法运算出错: {str(e)}") from e

    def inputShow(self, **kwargs):
        numbers = kwargs['args']['numbers']
        expr = " / ".join(map(str, numbers))
        return f"执行除法运算: {expr}"

    def outputShow(self, kwargs):
        return f"{kwargs['stdout']}", []

    def summary(self, kwargs):
        report = "stdout: " + kwargs["stdout"] + "\n" + "stderr: " + kwargs["stderr"] + "\n"
        return f"除法运算运算结果：{report}"

class math_power_calculator(Tool, calltype="python"):
    """
        进行单个数的特定次幂运算

        Args:
            number (float): 必需。底数
            exponent (float): 必需。指数
    """
    DISPLAY_NAME = "幂运算工具"
    CONDA_ENV = 'abacus-env'
    NETWORK = False
    collection_name = "MATH"
    PARTITION = "cpu"
    LEVEL = 0
    SIF = "abacus:1.0.5"
    
    def call(self, kwargs):
        number = float(kwargs['args']['number'])
        exponent = float(kwargs['args']['exponent'])
        
        try:
            result = np.power(number, exponent)
            print(f"幂运算结果: {result}")
        except Exception as e:
            print(f"幂运算出错: {str(e)}")
            raise RuntimeError(f"幂运算出错: {str(e)}") from e

    def inputShow(self, **kwargs):
        number = kwargs['args']['number']
        exponent = kwargs['args']['exponent']
        return f"执行幂运算: {number}^{exponent}"

    def outputShow(self, kwargs):
        return f"{kwargs['stdout']}", []

    def summary(self, kwargs):
        report = "stdout: " + kwargs["stdout"] + "\n" + "stderr: " + kwargs["stderr"] + "\n"
        return f"幂运算运算结果：{report}"

class math_root_calculator(Tool, calltype="python"):
    """
        进行单个数的特定次开根号运算

        Args:
            number (float): 必需。被开方数
            degree (float): 必需。根指数
    """
    DISPLAY_NAME = "开方运算工具"
    CONDA_ENV = 'abacus-env'
    NETWORK = False
    collection_name = "MATH"
    PARTITION = "cpu"
    LEVEL = 0
    SIF = "abacus:1.0.5"
    
    def call(self, kwargs):
        number = float(kwargs['args']['number'])
        degree = float(kwargs['args']['degree'])
        
        try:
            if degree == 0:
                raise ValueError("根指数不能为零")
            result = np.power(number, 1/degree)
            print(f"开方运算结果: {result}")
        except Exception as e:
            print(f"开方运算出错: {str(e)}")
            raise RuntimeError(f"开方运算出错: {str(e)}") from e

    def inputShow(self, **kwargs):
        number = kwargs['args']['number']
        degree = kwargs['args']['degree']
        return f"执行开方运算: {degree}√{number}"

    def outputShow(self, kwargs):
        return f"{kwargs['stdout']}", []

    def summary(self, kwargs):
        report = "stdout: " + kwargs["stdout"] + "\n" + "stderr: " + kwargs["stderr"] + "\n"
        return f"开方运算运算结果：{report}"
