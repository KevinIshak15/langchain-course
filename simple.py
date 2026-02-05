from dotenv import load_dotenv
load_dotenv()


from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch

from schemas import AgentResponse

tools = [TavilySearch()]
model = ChatOpenAI(model="gpt-4")

agent = create_agent(model, tools = tools, response_format=AgentResponse)

def main():    
    result = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "search for 3 job openings for software engineers in San Francisco and summarize the results"
                }
            ]
        }
    )
    print(result["structured_response"])

if __name__ == "__main__":
    main()
