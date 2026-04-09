from adam_community.tool import Tool
from adam_community.util import completionCreate


reasoning_model = 'ep-20250221101712-fz88h' 
class reasoning(Tool, calltype="python"):
    """调用高级推理能力的AI模型，提供问题解决思路、灵感或推理逻辑。此工具连接到专门的推理模型，可以协助解决复杂的思考问题。注意：该推理模型无法获取当前对话的完整上下文，也不了解您可用的其他工具。使用时请提供足够的背景信息和明确的请求，以获得最佳回答。
    
    Args:
        context (str): 必需，用户先前问题的上下文摘要。应包含足够的背景信息，使推理模型理解情境。
        summary (str): 必需，用户当前提问的简明摘要。应清晰表达用户的核心问题。
        query (str): 必需，向推理模型提出的具体请求。可以是寻求解决方案、分析思路或创新想法等。
        
    Examples:
        >>> # 请求推理模型帮助分析ABACUS计算结果
        >>> reasoning(
        ...     context="用户正在进行Si晶体的能带结构计算，遇到收敛问题",
        ...     summary="用户询问如何解决SCF计算不收敛的问题",
        ...     query="请分析可能导致硅晶体SCF计算不收敛的原因，并提供可能的解决方案"
        ... )
        
        >>> # 请求推理模型提供创新研究思路
        >>> reasoning(
        ...     context="用户正在研究二维材料的热电性能",
        ...     summary="用户想知道如何提高二维材料的热电优值",
        ...     query="请提供几种可能的方法来调控二维材料的热电性能，特别是提高塞贝克系数的策略"
        ... )
    """
    DISPLAY_NAME = "推理思考助手"
    SIF = "adam-base:1.0.0"
    NETWORK = True
    LEVEL = 0
    
    def call(self, kwargs):
        prompts = [{"role": "system", "content": "现在的user是一个推理能力较弱的AI模型，他现在需要你帮忙处理一下实际用户相关的推理问题。"},
                   {"role": "user", "content": f"我的问题的上下文可以总结为这样：{kwargs['args']['context']}"},
                   {"role": "user", "content": f"我的用户现在又问了一个问题，内容是这样：{kwargs['args']['summary']}"},
                   {"role": "user", "content": f"我现在对你的请求是：{kwargs['args']['query']}"}]
        request_params = {
            "messages": prompts,
            "stream": False,
            "model": reasoning_model,
            "max_tokens": 4096, 
            "temperature": 0.7,
        }
        completion = completionCreate(request_params)
        print(completion.choices[0].message.content)

    def inputShow(self, **kwargs):
        return "调用推理模型深入思考问题中"

    def outputShow(self, kwargs):
        return "推理模型思考完毕", []
