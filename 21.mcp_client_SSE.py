from dotenv import load_dotenv
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.prebuilt import create_react_agent
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
import asyncio

load_dotenv()

llm = ChatOpenAI(model='gpt-4o')

client = MultiServerMCPClient({
    'house_tax':{
        'command' : 'python',
        'url' : "http://127.0.0.1:8000/sse", #stdio와 다른 부분
        "transport":'sse',  #stdio와 다른 부분
    }
    # multi server 이기 때문에 여러 mcp server 에 연결될 수 있다.
    # 새로운 서버를 만들었다면 딕셔너리에 위와 같이 원소를 추가해주면 된다.
})

# stream_generator 는 비동기 제너레이터이므로 일반 for 문이 아닌 async for 로 순회 가능. 그리고 async for 를 사용하려면 aysnd def 에 담겨야함.
# 이 코루틴 함수를 실행시키려면 await keyword 필요함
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
    
async def run_agent(query):
    tools = await client.get_tools()
    system_prompt = await client.get_prompt(server_name='house_tax', prompt_name='house_tax_system_prompt',arguments={}) # arg가 없어도 빈 딕셔너리를 넣어줘야 한다.

    agent = create_react_agent(llm,tools) # 서버의 툴 목록을 가져온다. 

    message =  system_prompt + [HumanMessage(content=query)] 
    stream_generator = agent.astream({'messages':message}) #async 니까 astream 으로 바꿔야함. 그러면 출력할 때도 기존의 방식으로 chunk를 출력할 수 없으므로 별도 함수로 처리해야함.
     
    #이 코드는 LangGraph 에이전트가 추론하고 도구를 사용하는 전 과정을 '생중계(Streaming)'로 받아오겠다는 선언
    #단순히 결과만 툭 던져주는 invoke와 달리, 에이전트가 어떤 생각을 하고, 어떤 도구를 호출하며, 최종적으로 어떤 답을 내는지 **실시간 단계별 데이터(Chunk)**를 생성하는 비동기 제너이터를 만드는 부분
    all_chunks = await process_stream(stream_generator)

    if all_chunks:
        final_result = all_chunks[-1]
        print('final_chunk : ',final_result )


query = '5억짜리 집 1채, 10억짜리 집 1채, 20억짜리 집 1채를 가지고 있을 때 세금을 얼마나 내나요?'
asyncio.run(run_agent(query))
