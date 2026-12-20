import ast, operator, os, shutil, datetime
from zoneinfo import ZoneInfo

import psycopg
import requests
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

load_dotenv()
API_KEY = os.environ["GEMINI_API_KEY"]
MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"

app = FastAPI(title="Agentic AI System")


def db():
    return psycopg.connect(
        host=os.getenv("DB_HOST", "localhost"),
        dbname=os.getenv("DB_NAME"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
    )


# ---------- Tools the agent can use ----------
def get_current_time(timezone: str = "Asia/Karachi"):
    try:
        now = datetime.datetime.now(ZoneInfo(timezone))
        return now.strftime("%A, %d %B %Y %H:%M:%S") + f" ({timezone})"
    except Exception:
        return f"Unknown timezone: {timezone}"


OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def calculate(expression: str):
    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            return OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -ev(n.operand)
        raise ValueError("Only + - * / and numbers are allowed")

    try:
        return str(ev(ast.parse(expression, mode="eval").body))
    except Exception as e:
        return f"Error: {e}"


def get_server_status():
    total, used, free = shutil.disk_usage("/")
    load1, load5, load15 = os.getloadavg()
    return (
        f"Disk: {used // 2**30} GB used of {total // 2**30} GB. "
        f"Load average (1/5/15 min): {load1:.2f}, {load5:.2f}, {load15:.2f}."
    )


TOOL_FUNCS = {
    "get_current_time": get_current_time,
    "calculate": calculate,
    "get_server_status": get_server_status,
}

TOOLS = [{
    "functionDeclarations": [
        {
            "name": "get_current_time",
            "description": "Get the current date and time in a timezone such as Asia/Karachi or UTC.",
            "parameters": {
                "type": "object",
                "properties": {"timezone": {"type": "string"}},
            },
        },
        {
            "name": "calculate",
            "description": "Evaluate a math expression using + - * / and numbers.",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"],
            },
        },
        {
            "name": "get_server_status",
            "description": "Get this server's disk usage and CPU load.",
        },
    ]
}]

SYSTEM = (
    "You are a helpful AI agent running on a Linux cloud server. "
    "Use the available tools whenever they help answer the user's request."
)


# ---------- The agent loop ----------
def run_agent(prompt: str):
    contents = [{"role": "user", "parts": [{"text": prompt}]}]
    used, results = [], []
    for _ in range(4):
        r = requests.post(
            URL,
            headers={"x-goog-api-key": API_KEY},
            json={
                "contents": contents,
                "tools": TOOLS,
                "systemInstruction": {"parts": [{"text": SYSTEM}]},
            },
            timeout=120,
        )
        r.raise_for_status()
        content = r.json()["candidates"][0]["content"]
        contents.append(content)
        parts = content.get("parts", [])
        calls = [p["functionCall"] for p in parts if "functionCall" in p]
        if not calls:
            return "".join(p.get("text", "") for p in parts), used, results
        replies = []
        for c in calls:
            func = TOOL_FUNCS.get(c["name"])
            out = func(**c.get("args", {})) if func else "Unknown tool"
            used.append(c["name"])
            results.append(str(out))
            replies.append({"functionResponse": {"name": c["name"], "response": {"result": out}}})
        contents.append({"role": "user", "parts": replies})
    return "Stopped: too many tool steps.", used, results


# ---------- Web API ----------
class Ask(BaseModel):
    prompt: str


@app.post("/ask")
def ask(body: Ask):
    answer, used, results = run_agent(body.prompt)
    with db() as conn:
        conn.execute(
            "INSERT INTO agent_history (user_prompt, tool_used, tool_result, final_answer) "
            "VALUES (%s, %s, %s, %s)",
            (body.prompt, ", ".join(used), " | ".join(results), answer),
        )
    return {"answer": answer, "tools_used": used}


@app.get("/history")
def history():
    with db() as conn:
        rows = conn.execute(
            "SELECT id, user_prompt, tool_used, final_answer, created_at "
            "FROM agent_history ORDER BY id DESC LIMIT 10"
        ).fetchall()
    return [
        {"id": r[0], "prompt": r[1], "tool": r[2], "answer": r[3], "time": str(r[4])}
        for r in rows
    ]


@app.get("/health")
def health():
    return {"status": "ok"}


PAGE = """
<!doctype html><html><head><meta charset="utf-8"><title>Agentic AI</title>
<style>body{font-family:sans-serif;max-width:700px;margin:40px auto;padding:0 16px}
input{width:75%;padding:8px}button{padding:8px 14px}
pre{background:#eee;padding:12px;white-space:pre-wrap}</style></head><body>
<h2>Agentic AI System</h2>
<p>Try: "What time is it in Karachi?", "Calculate 245*18", "How is the server doing?"</p>
<input id="q" placeholder="Type an instruction"> <button onclick="go()">Ask</button>
<pre id="out"></pre>
<script>
async function go(){
  const out=document.getElementById('out'); out.textContent='Thinking...';
  const r=await fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({prompt:document.getElementById('q').value})});
  const d=await r.json();
  out.textContent=d.answer+'\\n\\nTools used: '+(d.tools_used||[]).join(', ');
}
</script></body></html>
"""


@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE
