from dotenv import load_dotenv
load_dotenv()

from langchain_classic import hub
from langchain_classic.agents import AgentExecutor
from langchain_classic.agents import create_react_agent
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch

#from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda

from prompt import REACT_PROMPT_WITH_FORMAT_INSTRUCTIONS
from schemas import AgentResponse

tools = [TavilySearch()]
llm = ChatOpenAI(model="gpt-4")
llm_structured = llm.with_structured_output(AgentResponse)
react_prompt = hub.pull("hwchase17/react")
#output_parser = PydanticOutputParser(pydantic_object=AgentResponse)
react_prompt_with_format_instructions = PromptTemplate(
    template=REACT_PROMPT_WITH_FORMAT_INSTRUCTIONS,
    input_variables=["input", "tool_names", "agent_scratchpad"]).partial(format_instructions="")


agent = create_react_agent(llm = llm, tools = tools, prompt=react_prompt_with_format_instructions)

agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
extracted_output = RunnableLambda(lambda x: (x["output"]))
#parse_output = RunnableLambda(lambda x: output_parser.parse(x))

chain = agent_executor | extracted_output | llm_structured

def main():
    print("Hello from langchain-course!")
    
    result = chain.invoke(
        input = {
            "input": "search for 3 job openings for software engineers in San Francisco and summarize the results"
        }

    )
    print(result)

if __name__ == "__main__":
    main()
