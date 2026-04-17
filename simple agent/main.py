from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langchain.tools import tools
from langgraph.prebuilt import create_react_agent
from dotenv import load_dotenv

load_dotenv()

@tool
def sum_calculator(a: int, b: int) -> int:
    """Useful for performing basic calculations with integers."""
    return f'The sum of {a} and {b} is {a + b}.'


def main():
    llm = ChatOpenAI(temperature=0) #model
    tools = [sum_calculator] #comma separated list of tools
    agent_executor = create_react_agent(llm, tools) #create the simple agent

    print("Welcome to the simple agent!. Type 'quit' to exit.")
    print("You can ask me to perform calculations or chat with me.")
    while True:
        user_input = input("\nYou: ").strip()
        if user_input == "quit":
            break
        else:
            #response = agent_executor.run(user_input)
            print("Agent: ", end="") #disable the line break using end=""

            #stream the response
            for chunk in agent_executor.stream(
                {"messages": [HumanMessage(content=user_input)]}
            ):
                #check the chunk for the agent response and messages
                if "agent" in chunk and "messages" in chunk["agent"]:
                    for message in chunk["agent"]["messages"]:
                        print(message["content"], end="") #get the message content


if __name__ == "__main__":
    main()