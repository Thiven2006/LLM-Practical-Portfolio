import subprocess
import time
import pyautogui

from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage

# 1. Initialize LLM
llm = ChatOllama(model="llama3.2:3b", temperature=0)


# 2. Calculator tool (Mac version)
@tool
def open_calculator(expression: str) -> str:
    """Open the Calculator app and enter a mathematical expression."""
    allowed = set("0123456789+-*/(). ")
    if not expression or not all(c in allowed for c in expression):
        return "Invalid mathematical expression."

    print("\n[EXECUTING] Opening Calculator...")
    subprocess.Popen(["open", "-a", "Calculator"])
    time.sleep(3)
    subprocess.run(["osascript", "-e", 'tell application "Calculator" to activate'])
    time.sleep(1)

    pyautogui.write(expression.replace(" ", ""), interval=0.2)
    pyautogui.press("enter")
    time.sleep(1)

    print("[SUCCESS] Expression entered into Calculator.")
    return f"Entered {expression} into Calculator."


# 3. Register tool
tools = [open_calculator]
tool_map = {t.name: t for t in tools}
agent = llm.bind_tools(tools)


# 4. Agent execution loop
def run_agent(question):
    messages = [
        SystemMessage(
            content="""You are a desktop AI agent.
When the user asks you to calculate anything, you MUST call the open_calculator tool.
Never calculate the answer yourself.
Pass the complete expression to the tool."""
        ),
        HumanMessage(content=question),
    ]

    while True:
        response = agent.invoke(messages)
        messages.append(response)

        if response.tool_calls:
            for call in response.tool_calls:
                print("\n[TOOL SELECTED]", call["name"])
                print("[TOOL ARGUMENTS]", call["args"])
                result = tool_map[call["name"]].invoke(call["args"])
                print("[TOOL RESULT]", result)
                messages.append(
                    ToolMessage(content=str(result), tool_call_id=call["id"])
                )
        else:
            return response.content


# 5. Chat interface
print("\n===================================")
print(" STUDENT AI AGENT")
print("===================================")

while True:
    question = input("\nYou: ")
    if question.lower() in ["exit", "quit"]:
        break
    print("\nAgent:", run_agent(question))
