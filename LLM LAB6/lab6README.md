# Lab 6: Tool-Using AI Agent with Ollama (Parts A-D)

**Module:** PUSL 3205 - Large Language Models and Generative AI
**Name / Student ID:** [Add here]

## Overview
| Part | Content |
|---|---|
| A | Calculator agent and multiple tools |
| B | Memory using SQLite |
| C | RAG search over the university knowledge base |
| D | Google Calendar tools |

## Setup (Windows PowerShell)
```powershell
.\rag_env\Scripts\Activate.ps1
ollama list    # llama3.2:3b and qwen3-embedding:0.6b
pip install langchain langchain-ollama langchain-chroma pyautogui pygetwindow psutil google-api-python-client google-auth-oauthlib tzdata
```
Put `agent.py` in the Lab 5 folder so it can use `ingest.py` and `chroma_db`.

## Google Calendar Configuration (Part D)
1. Create a project in Google Cloud Console.
2. Enable the **Google Calendar API**.
3. Configure the OAuth consent screen and add your email as a test user.
4. Create an **OAuth client ID** of type **Desktop app**.
5. Download the JSON file and save it as `credentials.json` next to `agent.py`.

Never share or commit `credentials.json` or `token.json`. Add both to `.gitignore`.

## Code (`agent.py`)
```python
import ast, operator, os, platform, sqlite3, subprocess, time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langchain_ollama import ChatOllama

TZ = ZoneInfo("Asia/Colombo")

def confirm(action):
    return input(f"Allow: {action}? (y/n) ").lower() == "y"

# ---------- Part A ----------
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.USub: operator.neg}

def solve(n):
    if isinstance(n, ast.Constant) and type(n.value) in (int, float): return n.value
    if isinstance(n, ast.BinOp): return OPS[type(n.op)](solve(n.left), solve(n.right))
    if isinstance(n, ast.UnaryOp): return OPS[type(n.op)](solve(n.operand))
    raise ValueError("Unsupported expression")

@tool
def calculator(expression: str) -> str:
    """Calculate an arithmetic expression such as 25*4."""
    expression = expression.replace("×", "*").replace("÷", "/")
    result = solve(ast.parse(expression, mode="eval").body)
    if os.name == "nt":
        import pyautogui
        subprocess.Popen("calc.exe"); time.sleep(2)
        pyautogui.write(expression.replace(" ", "") + "=", interval=0.1)
    return str(result)

@tool
def current_datetime() -> str:
    """Get the current date and time."""
    return datetime.now(TZ).strftime("%A %d %B %Y, %H:%M")

@tool
def write_notepad(text: str) -> str:
    """Open Notepad and type the given text."""
    import pyautogui
    subprocess.Popen("notepad.exe"); time.sleep(2)
    pyautogui.write(text, interval=0.05)
    return "Text written in Notepad"

@tool
def search_files(directory: str, pattern: str) -> str:
    """Search a directory for files, for example pattern *.pdf."""
    found = [str(p) for p in Path(directory).rglob(pattern)]
    return "\n".join(found[:50]) or "No files found"

@tool
def create_file(path: str, content: str) -> str:
    """Create a new text file with the given content."""
    if not confirm(f"create {path}"): return "Cancelled"
    with open(path, "x", encoding="utf-8") as f: f.write(content)
    return "File created"

@tool
def system_info() -> str:
    """Get operating system, processor and memory information."""
    import psutil
    return (f"OS: {platform.system()} {platform.release()}, "
            f"Processor: {platform.processor()}, "
            f"RAM: {psutil.virtual_memory().total / 1024**3:.1f} GB")

# ---------- Part B ----------
db = sqlite3.connect("memory.db", check_same_thread=False)
db.execute("CREATE TABLE IF NOT EXISTS memory (info TEXT UNIQUE)")

@tool
def save_memory(info: str) -> str:
    """Save a fact about the user, such as their name."""
    with db: db.execute("INSERT OR IGNORE INTO memory VALUES (?)", (info,))
    return "Saved"

@tool
def search_memory(query: str) -> str:
    """Retrieve previously stored information about the user."""
    rows = db.execute("SELECT info FROM memory").fetchall()
    return "\n".join(r[0] for r in rows) or "No memories found"

# ---------- Part C ----------
@tool
def search_university_knowledge(query: str) -> str:
    """Search university documents for courses, modules and policies."""
    from ingest import get_db
    docs = get_db().similarity_search(query, k=4)
    return "\n\n".join(f"{d.metadata.get('source')}: {d.page_content}" for d in docs) or "Nothing found"

# ---------- Part D ----------
def calendar():
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build
    scopes = ["https://www.googleapis.com/auth/calendar.events"]
    creds = Credentials.from_authorized_user_file("token.json", scopes) if os.path.exists("token.json") else None
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            creds = InstalledAppFlow.from_client_secrets_file("credentials.json", scopes).run_local_server(port=0)
        Path("token.json").write_text(creds.to_json())
    return build("calendar", "v3", credentials=creds)

@tool
def todays_schedule() -> str:
    """List today's Google Calendar events."""
    start = datetime.now(TZ).replace(hour=0, minute=0, second=0, microsecond=0)
    items = calendar().events().list(
        calendarId="primary", timeMin=start.isoformat(),
        timeMax=(start + timedelta(days=1)).isoformat(),
        singleEvents=True, orderBy="startTime").execute().get("items", [])
    return "\n".join(f"{e['start'].get('dateTime', e['start'].get('date'))} {e.get('summary', '(no title)')}"
                     for e in items) or "No events today"

@tool
def create_event(title: str, start: str, duration_minutes: int = 60) -> str:
    """Create a calendar event. start format: YYYY-MM-DDTHH:MM."""
    begin = datetime.fromisoformat(start).replace(tzinfo=TZ)
    if not confirm(f"create event '{title}' at {begin}"): return "Cancelled"
    end = begin + timedelta(minutes=duration_minutes)
    body = {"summary": title,
            "start": {"dateTime": begin.isoformat()},
            "end": {"dateTime": end.isoformat()}}
    return calendar().events().insert(calendarId="primary", body=body).execute().get("htmlLink")

# ---------- Agent loop ----------
tools = [calculator, current_datetime, write_notepad, search_files, create_file, system_info,
         save_memory, search_memory, search_university_knowledge, todays_schedule, create_event]
by_name = {t.name: t for t in tools}
llm = ChatOllama(model="llama3.2:3b", temperature=0).bind_tools(tools)

history = [SystemMessage(content=
    "You are a student assistant. Use tools when needed. Save personal facts with save_memory. "
    f"Today is {datetime.now(TZ):%Y-%m-%d}.")]

while True:
    q = input("\nYou: ")
    if q.lower() in ("exit", "quit"): break
    history.append(HumanMessage(content=q))
    for _ in range(5):
        reply = llm.invoke(history)
        history.append(reply)
        if not reply.tool_calls: break
        for call in reply.tool_calls:
            print("[TOOL]", call["name"], call["args"])
            try:
                result = by_name[call["name"]].invoke(call["args"])
            except Exception as e:
                result = f"Error: {e}"
            history.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
    print("Agent:", reply.content or "No final answer")
```

## Run
```powershell
python agent.py
```

## Test Cases
| No. | Part | Query | Result |
|---|---|---|---|
| 1 | A | Calculate 25 × 4 | [Add] |
| 2 | A | What is the date today? | [Add] |
| 3 | A | Open Notepad and write Hello Students | [Add] |
| 4 | A | Find all PDF files in D:\MSC AI | [Add] |
| 5 | A | Create a file called test.txt in D:\MSC AI with Hello World | [Add] |
| 6 | A | Show my computer specifications | [Add] |
| 7 | B | My name is Alex. (restart) What is my name? | [Add] |
| 8 | C | What are the main subjects in the Computer Science degree? | [Add] |
| 9 | D | What is my schedule today? | [Add] |
| 10 | D | Create an event "Study session" tomorrow at 10:00 | [Add] |

## Limitations
- A small local model may choose the wrong tool or arguments.
- Notepad and Calculator automation works only on Windows and needs the window to stay in focus.
- Memory search returns all saved facts, which does not scale well.
