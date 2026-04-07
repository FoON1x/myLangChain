"""
官方教程文档Quickstart
用于快速理解LangGraph创建Agent流程

LangChain创建Agent有两种方式：
    1.Graph API： 定义一个由节点和边组成的图。
    2.Function API：使用while循环等常规代码结构定义Agent。

该文档使用Graph API
"""
import os
from dotenv import load_dotenv
from pprint import pprint
from langchain.tools import tool
from langchain_openai import ChatOpenAI


load_dotenv(override=True)

# ==================基本定义======================

# 1. 定义模型
model = ChatOpenAI(
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    model="qwen3.5-flash",
)

# 2. 定义tools
@tool
def multiply(a: int, b: int) -> int:
    """
    'a'乘'b'
    
    Args:
        a: First int
        b: Second int
    """
    return a * b

@tool
def add(a: int, b: int) -> int:
    """
    'a'加'b'

    Args:
        a: First int
        b: Second int
    """
    return a + b

@tool
def divide(a: int, b: int) -> int:
    """
    'a'除'b'
    
    Args:
        a: First int
        b: Second int
    """
    return a / b


tools = [add, multiply, divide]
tools_by_name = {tool.name: tool for tool in tools}
model_with_tool = model.bind_tools(tools)   # 给模型绑定工具
# model: <class 'langchain_openai.chat_models.base.ChatOpenAI'>
# ->
# model_with_tool: <class 'langchain_core.runnables.base.RunnableBinding'>
# create_agent: <class 'langgraph.graph.state.CompiledStateGraph'>

from langchain.messages import AnyMessage, HumanMessage, SystemMessage, AIMessage, ToolMessage
from typing_extensions import Annotated, TypedDict
import operator
# operator 提供了一系列对应 Python 内置运算符的函数接口
# 它把 +、-、*、>、[] 等符号变成了可以直接调用的函数

# ==================定义节点和边======================

# 1. 定义流转信息，下面定义的MessagedState将作为整个工作流流转的信息
# Annotated是带有元数据的类型标注
# UserId = Annotated[int, "用户的唯一标识符"]
class MessagesState(TypedDict): # 后续的state都是它
    # Annotated 类型与 operator.add 配合使用，确保新消息是追加到现有列表中，而不是替换它
    # 当 LangGraph 更新状态时，它会调用：new_state = operator.add(old_state, update)
    messages: Annotated[list[AnyMessage], operator.add] # 用于流转的messages(context)
    llm_call: int   # 记录了LLM的调用次数，每调用一回就加一


# 2. 定义LLM Node
def llm_call(state: dict) -> MessagesState:
    """LLM决定是否调用工具"""

    return {
        "messages": [
            # 模型调用
            model_with_tool.invoke(
                [
                    SystemMessage(
                        content="你是一个智能助手，负责对一组输入进行算术运算。"
                    )
                ]
                + state["messages"] # 追加messages，所有messages都保存在state中
            )
        ],
        "llm_calls": state.get('llm_calls', 0) + 1
    }


# 3. 定义工具节点
def tool_node(state: dict):
    """执行工具调用"""
    result = []
    # 执行最后一个（最新的）message中的工具调用
    for tool_call in state["messages"][-1].tool_calls:
        tool = tools_by_name[tool_call["name"]]         # 取出工具
        observation = tool.invoke(tool_call["args"])    # 执行工具
        result.append(ToolMessage(content=observation, tool_call_id=tool_call["id"]))

    return {"messages": result} # 返回所有工具调用: {[ToolMessage]}



from typing import Literal
from langgraph.graph import StateGraph, START, END

# 4. 定义条件边
def should_continue(state: MessagesState) -> Literal["tool_node", END]:
    """根据LLM是否需要进行工具调用，来决定是继续循环还是停止循环"""

    messages = state["messages"]
    last_message = messages[-1]

    # 如果LLM需要tool_call，则执行tool
    if last_message.tool_calls:     # 只有AIMessages有tool_calls属性
        return "tool_node"

    # 否则结束
    return END


if __name__ == "__main__":
    # workflow
    agent_builder = StateGraph(MessagesState)

    # 加入节点
    agent_builder.add_node("llm_call", llm_call)
    agent_builder.add_node("tool_node", tool_node)

    # 增加边连接
    agent_builder.add_edge(START, "llm_call")   # START -> llm_call
    agent_builder.add_conditional_edges(        # llm_call -> should_continue -> tool_node
        "llm_call",                             #                             -> END
        should_continue,
        ["tool_node", END]
    )
    agent_builder.add_edge("tool_node", "llm_call") # tool_node -> llm_call

    # 编译Agent
    agent = agent_builder.compile()

    # 可视化
    from IPython.display import Image, display
    # 保存为 PNG 图片
    graph_png = agent.get_graph(xray=True).draw_mermaid_png()
    with open("./images/quick_start_graph.png", "wb") as f:
        f.write(graph_png)
    print("图表已保存到 quick_start_graph.png")
    # display(Image(agent.get_graph(xray=True).draw_mermaid_png()))

    # 推理
    messages = [HumanMessage(content="3加4")]
    messages = agent.invoke({"messages": messages})
    for m in messages["messages"]:
        m.pretty_print()
        # if isinstance(m, AIMessage):
        #     print(m.tool_calls)

