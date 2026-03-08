from dotenv import load_dotenv
import asyncio
import nest_asyncio
from langgraph.graph import StateGraph, START, END, MessagesState
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.prebuilt import ToolNode
from langchain_core.messages import SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import START, END
from langgraph.prebuilt import tools_condition
from langchain_core.messages import HumanMessage

load_dotenv()

class AgentState(MessagesState):
    pass

graph_builder =  StateGraph(MessagesState)

query = '5억 짜리 집 1채, 10억 짜리 집 1채, 20억 짜리 집 1채 갖고 있을 경우 세금을 얼마나 내나요?'

# 실행 준비
async def process_stream(stream_generator):
    results = []
    try:
        async for chunk in stream_generator:

            key = list(chunk.keys())[0]
            
            if key == 'agent':
                # Agent 메시지의 내용을 가져옴. 메세지가 비어있는 경우 어떤 도구를 어떻게 호출할지 정보를 가져옴
                content = chunk['agent']['messages'][0].content if chunk['agent']['messages'][0].content != '' else chunk['agent']['messages'][0].additional_kwargs
                print(f"'agent': '{content}'")
            
            elif key == 'tools':
                # 도구 메시지의 내용을 가져옴
                for tool_msg in chunk['tools']['messages']:
                    print(f"'tools': '{tool_msg.content}'")
            
            results.append(chunk)
        return results
    except Exception as e:
        print(f"Error processing stream: {e}")
        return results

async def run_agent():
    # 툴 준비
    client = MultiServerMCPClient({
        'house_tax':{
            'command' : 'python',
            'args' : ["./20.mcp_server_STDIO.py"], #stdio와 다른 부분
            "transport":'stdio',  #stdio와 다른 부분            
        }
    })

    # 노드 만들기 
    small_llm = ChatOpenAI(model='gpt-4o-mini')
    tool_list = await client.get_tools()
    llm_with_tools = small_llm.bind_tools(tool_list) 

    #1. 툴 노드
    tool_node = ToolNode(tool_list) 

    #2. agent 노드
    def agent(state: MessagesState) -> MessagesState:
        """
        에이전트 함수는 주어진 상태에서 메시지를 가져와
        LLM과 도구를 사용하여 응답 메시지를 생성합니다.

        Args:
            state (MessagesState): 메시지 상태를 포함하는 state.

        Returns:
            MessagesState: 응답 메시지를 포함하는 새로운 state.
        """
        system_message_content = """당신의 역할은 주택에 대한 종합부동산세를 계산하는 것입니다. 
        사용자의 질문이 들어오면, 사용자의 질문을 바탕으로 종합부동산세를 계산해주세요.
        종합부동산세를 계산하기 위해서는 과세표준을 어떻게 계산할지 파악해야하고, 
        사용자에 질문에 따른 공제액을 파악해야 하고, 
        사용자에 질문에 따른 공정시장가액비율을 파악해야 합니다.
        이 세가지를 파악하고 나면, 종합부동산세를 계산해주세요.
        """
        system_message = SystemMessage(content=system_message_content)
        messages = [system_message] + state['messages']
        response = llm_with_tools.invoke(messages)
        return {'messages': [response]}


    # 그래프 만들기
    graph_builder.add_node('agent', agent)
    graph_builder.add_node('tools', tool_node)
    graph_builder.add_edge(START, 'agent')
    graph_builder.add_conditional_edges(
        'agent',
        tools_condition
    )
    graph_builder.add_edge('tools', 'agent')
    graph = graph_builder.compile()

    stream_generator = graph.astream({'messages':[HumanMessage(query)]})
    all_chunks = await process_stream(stream_generator)

    if all_chunks:
        final_result = all_chunks[-1]
        print('final_chunk : ',final_result )

# 실행 
asyncio.run(run_agent())




