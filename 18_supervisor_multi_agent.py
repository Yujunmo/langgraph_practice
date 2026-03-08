# %%
'''
[ multi agent architectures ]
- single agent ( agent 1개가 여러개의 툴을 사용해서 답을 냄 ) 
- network ( 여러개의 agent가 서로 소통함. 그 중 누군가가 최종 답을 내면서 프로세스가 끝남 )
- supervisor  ( 각각의 agent가 슈퍼바이저 에이전트하고만 소통함. 슈퍼바이저 에이전트를 제외한 에이전트들이 작업을 끝내고 슈퍼바이저에게 이를 알리면, 슈퍼바이저가 종합된 정보를 바탕으로 답을 내면서 END로 감)
- hierarchical ( 슈퍼바이저 에이전트가 서브 슈퍼바이저 에이전트들과 소통함 )
- custom ( workflow와 유사함 )
'''

# task 를 논리적으로 나눠 쪼개고, 각 단위별로 프롬프트를 작성하는게
# 비용, 속도, 답변의 질 면에서 더 좋다.

# %%
from dotenv import load_dotenv
load_dotenv()

# %%
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model = 'gpt-4o-mini')
small_llm = ChatOpenAI(model='gpt-4o-mini')

# %%
# 이전까진 노드들이 tool이엇다면, 지금부터 노드들은 agent이다. 
# 주제 : 시장조사, 주식조사, 재무제표 를 조사해서 최종적으로 해당 회사에 투자를 할지 말지 결정하는 agent

# %%
from langgraph.graph import MessagesState
from langgraph.types import Command
from langchain_core.messages import HumanMessage
from typing import Literal
from langchain_community.tools.yahoo_finance_news import YahooFinanceNewsTool
from langgraph.prebuilt import create_react_agent # 생각하는 agent. 도구를 제공하면 react_agent가 어떤 도구를 쓸지 판단해서 결과를 냄
from langchain_community.agent_toolkits.polygon.toolkit import PolygonToolkit
from langchain_community.utilities.polygon import PolygonAPIWrapper

#node 라는 개념은 다음 3가지로 [ 함수, 툴, 에이전트]로 구현할 수 있다. 
 
# def agent(state:MessagesState) ->MessagesState:
#     message =state['messages']
#     response = llm_with_tools.invoke(message)
#     return {'messages':[response]}

# 이전에는 agent 함수를 만들어서 agent 라는 노드를 만들었다. ( add_node ) 
# 이번엔 create_react_agent 라는 함수를 가져와서 agent 노드를 만든다. 


polygon = PolygonAPIWrapper()
toolkit = PolygonToolkit.from_polygon_api_wrapper(polygon)
polygon_tools = toolkit.get_tools()

# 시장조사 agent 
market_research_agent = create_react_agent(
    llm, 
    tools=[YahooFinanceNewsTool()] + polygon_tools,
    #state_modifier='You are a market researcher. Always use tools for up-to-date info and Provide fact only not opinions')
    state_modifier = """
You are a market researcher.

You MUST call one of the available tools before answering.
Do NOT answer from memory.
If the question involves financial data, news, or stock information,
you must retrieve data using a tool first.
After receiving tool output, summarize it factually.
""")


def market_research_node(state:MessagesState) -> Command[Literal["supervisor"]]:
    print(f"\n\nMarket : {state=}")
    result = market_research_agent.invoke(state) #현재 쥐어준 툴을 사용하지 않고, 자꾸 llm 이 자체 데이터로 응답중. 강제로 툴을 사용하게 하거나,  툴 자체로 응답하도록 코드를 짜야함. **
    print(f"{result['messages'][-1].additional_kwargs =}")

    return Command(
        # market_research_agent의 답변중 최종 답변만을 add_message하려고 한다. name을 주면, 이때 저장되는 메세지가 market_research 의 결과라는 추가 정보를 남기는 것이다.
        update={'messages': HumanMessage(content=result['messages'][-1].content, name='market_research')},
        goto='stock_research'
    )
 

# %%
# stock data 를 가져오는 에이전트
# langchain에서 기본적으로 제공하는 도구가 없어서 직접 만든다. ( YahooFinanceNewsTool 와 다르게  )

from langchain.tools import tool
import yfinance as yf

#create_react_agent 를 쓰거나 도구를 쓰면 함수의 인자값을 llm 이 스스로 찾아 넣기에 llm 서비스 개발이 용이해진다. 

@tool #--> YahooFinanceNewsTool 에 대응함
def get_stck_price(ticker:str)->dict:
    '''Given a stock ticker, return the price data for the past month'''
    stock_info = yf.download(ticker, period='1mo',interval="1d").to_dict()
    return stock_info

stock_research_tools = [get_stck_price]
stock_research_agent = create_react_agent(
    llm,
    tools=stock_research_tools,
    state_modifier='You are a stock researcher. Provide facts only not opinions'
)

def stock_research_node(state:MessagesState) -> Command[Literal["supervisor"]]:
    print(f"\n\nstock : {state=}")
    result = stock_research_agent.invoke(state)
    print(f"{result['messages'][-1].additional_kwargs =}")
    
    return Command(
        update = {'messages': [HumanMessage(content=result['messages'][-1].content, name = 'stock_research')]},
        goto='supervisor'
    )

# %%
@tool
def company_research_tool(ticker :str) -> dict:
    'Given a ticker, return the company information'
    company_info = yf.Ticker(ticker)
    financial_info = company_info.get_financials()
    sec_filings = company_info.get_sec_filings()
    return {
        'financial_info':financial_info,
        'sec_filings':sec_filings
    }

company_research_tools = [company_research_tool]
compnay_research_agent = create_react_agent(
    llm,
    tools = company_research_tools,
    state_modifier='You are a company researcher. Provide facts only not opinions'
)

def company_research_node(state:MessagesState) -> Command[Literal['supervisor']]:
    print(f"\n\ncompany : {state=}")
    result = compnay_research_agent.invoke(state) # agent 가 알아서 툴을 선택하고, 그 툴에 맞는 input 값을 알아서 넣는다. (티커처럼))
    print(f"{result['messages'][-1]=}")
    
    return Command(
        update={'messages':[HumanMessage(content=result['messages'][-1].content, name = 'company_research')]},
        goto='supervisor'
    )


# %%
from typing import Literal
from typing_extensions import TypedDict

from langgraph.graph import MessagesState, END
from langgraph.types import Command


#ALIAS
members = ["market_research", "stock_research", "company_research"]
options = members + ["FINISH"]

system_prompt = (
    "You are a supervisor tasked with managing a conversation between the"
    f" following workers: {members}. Given the following user request,"
    " respond with the worker to act next. Each worker will perform a"
    " task and respond with their results and status. When finished,"
    " respond with FINISH."
)


class Router(TypedDict):
    """Worker to route to next. If no workers needed, route to FINISH."""

    next: Literal[*options]



def supervisor_node(state: MessagesState) -> Command[Literal[*members, "analyzer"]]: #노트 alias
    """
    supervisor node입니다. 주어진 State를 기반으로 각 worker의 결과를 종합하고,
    다음에 수행할 worker를 결정합니다. 모든 작업이 완료되면 analyst node로 이동합니다.

    Args:
        state (MessagesState): 현재 메시지 상태를 나타내는 객체입니다.

    Returns:
        Command: 다음에 수행할 worker 또는 analyst node로 이동하기 위한 명령을 반환합니다.
    """
    messages = [
        {"role": "system", "content": system_prompt},
    ] + state["messages"]
    response = llm.with_structured_output(Router).invoke(messages)
    goto = response["next"]
    if goto == "FINISH":
        goto = "analyzer"

    # 슈퍼바이저 노드는 새로운 메세지를 만들지 않는다. 워커 노드들의 답변을 취합한다.
    return Command(goto=goto)

# %%
from langchain.prompts import PromptTemplate
analyze_prompt = PromptTemplate.from_template(
    '''Based on the given information beloew, please decide whether to buy,sell or hold the stock.
    information:{information}
'''
)

analyze_chain = analyze_prompt | llm 

def analyze_node(state:MessagesState)->MessagesState:

    answer = analyze_chain.invoke({"information": state})

    return {"messages":answer.content}

# %%
from langgraph.graph import StateGraph, START, END

graph_builder = StateGraph(MessagesState)

graph_builder.add_node('supervisor', supervisor_node)
graph_builder.add_node('market_research', market_research_node)
graph_builder.add_node('stock_research',stock_research_node)
graph_builder.add_node('company_research', company_research_node)
graph_builder.add_node('analyzer', analyze_node)

graph_builder.add_edge(START,'supervisor')
graph_builder.add_edge('analyzer',END)



graph = graph_builder.compile()

# %%
graph

# %%
for chunk in graph.stream({'messages':['user','would you invest in Joby Aviation in Feburary 2026?']}, stream_mode='values'):
    chunk['messages'][-1].pretty_print()

# %%
answer = graph.invoke({'messages':['user','would you invest in Samsung Electronic in Feburary 2026?']})


# %%
print(answer['messages'][-1].content)

# %%



