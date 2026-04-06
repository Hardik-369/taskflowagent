import os
import logging
import datetime
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

from google.cloud import datastore
from mcp.server.fastmcp import FastMCP

from google.adk import Agent

# ================= ENV =================
load_dotenv()
model_name = os.getenv("MODEL", "gemini-1.5-flash")

# ================= LOGGING =================
logging.basicConfig(level=logging.INFO)

# ================= DATABASE =================
db = datastore.Client()

# ================= MCP =================
mcp = FastMCP("ProductivityTools")

# =====================================================
# ===================== TOOLS ==========================
# =====================================================

# ---------- TASK TOOLS ----------
@mcp.tool()
def create_task(title: str, due_date: Optional[str] = None) -> str:
    key = db.key("Task")
    task = datastore.Entity(key=key)
    task.update({
        "title": title,
        "completed": False,
        "due_date": due_date,
        "created_at": datetime.datetime.now()
    })
    db.put(task)
    return f"Task created: {title} (ID: {task.key.id})"


@mcp.tool()
def get_tasks() -> str:
    query = db.query(kind="Task")
    tasks = list(query.fetch())

    if not tasks:
        return "No tasks found."

    res = ["📋 Tasks:"]
    for t in tasks:
        status = "✅" if t["completed"] else "⏳"
        res.append(f"{status} {t['title']} (ID: {t.key.id})")

    return "\n".join(res)


@mcp.tool()
def mark_done(task_id: str) -> str:
    task_id = int(''.join(filter(str.isdigit, task_id)))
    key = db.key("Task", task_id)
    task = db.get(key)

    if not task:
        return "Task not found."

    task["completed"] = True
    db.put(task)
    return f"Task {task_id} completed."


# ---------- CALENDAR TOOLS ----------
@mcp.tool()
def schedule_event(title: str, time: str) -> str:
    key = db.key("Event")
    event = datastore.Entity(key=key)
    event.update({
        "title": title,
        "time": time,
        "created_at": datetime.datetime.now()
    })
    db.put(event)
    return f"📅 Event scheduled: {title} at {time}"


@mcp.tool()
def list_events() -> str:
    query = db.query(kind="Event")
    events = list(query.fetch())

    if not events:
        return "No events scheduled."

    res = ["📅 Events:"]
    for e in events:
        res.append(f"{e['title']} at {e['time']} (ID: {e.key.id})")

    return "\n".join(res)


# ---------- NOTES ----------
@mcp.tool()
def save_note(title: str, content: str) -> str:
    key = db.key("Note")
    note = datastore.Entity(key=key)
    note.update({
        "title": title,
        "content": content,
        "created_at": datetime.datetime.now()
    })
    db.put(note)
    return f"📝 Note saved: {title}"


# =====================================================
# ================== AGENTS ============================
# =====================================================

# -------- TASK AGENT --------
task_agent = Agent(
    name="task_agent",
    model=model_name,
    instruction=lambda ctx: f"""
    You manage tasks.
    User request: {ctx.state.get("USER_PROMPT")}
    Use tools to create, list or complete tasks.
    """,
    tools=[create_task, get_tasks, mark_done]
)

# -------- CALENDAR AGENT --------
calendar_agent = Agent(
    name="calendar_agent",
    model=model_name,
    instruction=lambda ctx: f"""
    You manage calendar events.
    User request: {ctx.state.get("USER_PROMPT")}
    Schedule or view events.
    """,
    tools=[schedule_event, list_events]
)

# -------- NOTES AGENT --------
notes_agent = Agent(
    name="notes_agent",
    model=model_name,
    instruction=lambda ctx: f"""
    You manage notes.
    User request: {ctx.state.get("USER_PROMPT")}
    Save useful information as notes.
    """,
    tools=[save_note]
)

# -------- PLANNER AGENT --------
planner_agent = Agent(
    name="planner",
    model=model_name,
    instruction=lambda ctx: f"""
    You are a smart planner.

    Analyze the user request:
    {ctx.state.get("USER_PROMPT")}

    Decide which agent to call:
    - task_agent → tasks
    - calendar_agent → scheduling
    - notes_agent → notes

    You may call multiple agents if needed.
    """,
    sub_agents=[task_agent, calendar_agent, notes_agent]
)

# -------- ROOT AGENT --------
root_agent = Agent(
    name="root",
    model=model_name,
    instruction=lambda ctx: f"""
    You are the entry point.

    User input:
    {ctx.state.get("USER_PROMPT")}

    Pass it to planner.
    """,
    sub_agents=[planner_agent]
)

# =====================================================
# ===================== API ============================
# =====================================================

app = FastAPI()

class UserRequest(BaseModel):
    prompt: str


@app.post("/api/v1/productivity/chat")
async def chat(req: UserRequest):
    try:
        final = ""

        async for event in root_agent.run_async({
            "USER_PROMPT": req.prompt  # ✅ FIXED STATE PASSING
        }):
            if hasattr(event, "text") and event.text:
                final = event.text

        return {
            "status": "success",
            "reply": final or "Done"
        }

    except Exception as e:
        logging.error(str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# =====================================================
# ===================== RUN ============================
# =====================================================

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8080)