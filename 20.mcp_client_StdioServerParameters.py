from dotenv import load_dotenv
from langgraph.prebuilt import create_react_agent
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from langchain_mcp_adapters.tools import load_mcp_tools
from langchain_mcp_adapters.prompts import load_mcp_prompt
import asyncio

load_dotenv()
llm = ChatOpenAI(model='gpt-4o')
server_params = StdioServerParameters(
    command = "python",
    args=['./20.mcp_server_STDIO.py']
)

#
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
    async with stdio_client(server_params) as (read,write):
        async with ClientSession(read,write) as session:
            await session.initialize()

            tool = await load_mcp_tools(session)

            agent = create_react_agent(llm,tool)
            system_prompt = await load_mcp_prompt(session,"house_tax_system_prompt", arguments={})
            messages = system_prompt + [HumanMessage(query)]

            stream_generator = agent.astream({'messages':messages}) #async 니까 astream 으로 바꿔야함. 그러면 출력할 때도 기존의 방식으로 chunk를 출력할 수 없으므로 별도 함수로 처리해야함.

            all_chunks = await process_stream(stream_generator)

            #최종 답변 출력
            if all_chunks:
                final_result = all_chunks[-1]
                print('final_chunk : ',final_result)


query = '5억짜리 집 1채, 10억짜리 집 1채, 20억짜리 집 1채를 가지고 있을 때 세금을 얼마나 내나요?'
asyncio.run(run_agent(query))
