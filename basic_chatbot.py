from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_groq import ChatGroq
from typing import TypedDict, Annotated
import os
from dotenv import load_dotenv
import uuid

load_dotenv()


model = ChatGroq(api_key=os.getenv("GROQ_API_KEY"), model="qwen/qwen3-32b", temperature=0)

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]



def chat_node(state: ChatState):
    messages = state['messages']
    response = model.invoke(messages)
    return {"messages": [response]}



checkpointer = MemorySaver()
graph = StateGraph(ChatState)


graph.add_node('chat_node', chat_node)

graph.add_edge(START, 'chat_node')
graph.add_edge('chat_node', END)

workflow = graph.compile(checkpointer=checkpointer)
thread_id = uuid.uuid4()
config = {"configurable": {"thread_id": thread_id}}
while True:
    user = input("Type here: ")
    print("ME: ", user)
    if user.strip().lower() in ['exit', 'bye', 'quit']:
        break
    
    
    response = workflow.invoke({"messages": [HumanMessage(content=user)]}, config=config)
    print("AI: ", response['messages'][-1].content)

state = workflow.get_state_history(config=config)
print(list(state))
    

