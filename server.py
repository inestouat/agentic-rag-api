import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from crewai import Crew, Agent, Task, LLM
from crewai_tools import SerperDevTool
from dotenv import load_dotenv
import uvicorn

load_dotenv()

app = FastAPI(title="Agentic RAG API")

# Request model
class QueryRequest(BaseModel):
    query: str

# Initialize crew once at startup
crew_instance = None

@app.on_event("startup")
async def startup_event():
    global crew_instance
    
    print("Initializing AI agents...")
    
    local_llm = LLM(
        model="ollama/qwen2.5:3b",
        base_url="http://localhost:11434"
    )
    
    search_tool = SerperDevTool()
    
    researcher = Agent(
        role="Research Specialist",
        goal="Find comprehensive, accurate information about any topic",
        backstory="You are an expert researcher with access to real-time web search.",
        verbose=True,
        tools=[search_tool],
        llm=local_llm,
        max_iter=3
    )

    writer = Agent(
        role="Technical Writer",
        goal="Create clear, accurate responses based on research",
        backstory="You are a skilled writer who transforms research into well-structured answers.",
        verbose=True,
        llm=local_llm,
    )
    
    research_task = Task(
        description=(
            "Research the following query thoroughly: '{query}'\n"
            "1. Search for current, relevant information\n"
            "2. Identify key facts, figures, and developments"
        ),
        expected_output="A detailed research report with key findings",
        agent=researcher,
    )

    writing_task = Task(
        description=(
            "Based on the research, write a comprehensive answer to: '{query}'\n"
            "Requirements:\n"
            "- Start with a direct answer\n"
            "- Provide supporting details"
        ),
        expected_output="A well-structured, informative response",
        agent=writer,
        context=[research_task]
    )
    
    crew_instance = Crew(
        agents=[researcher, writer],
        tasks=[research_task, writing_task],
        verbose=True,
        process="sequential"
    )
    print("Agents ready!")

@app.post("/predict")
async def predict(request: QueryRequest):
    if not request.query:
        raise HTTPException(status_code=400, detail="No query provided")
    
    try:
        result = crew_instance.kickoff(inputs={"query": request.query})
        return {"output": {"status": "success", "result": str(result)}}
    except Exception as e:
        return {"output": {"status": "error", "message": str(e)}}

@app.get("/health")
async def health():
    return {"status": "ok"}

if __name__ == "__main__":
    print("Starting Agentic RAG API server...")
    print("Endpoint: http://0.0.0.0:8000/predict")
    uvicorn.run(app, host="0.0.0.0", port=8000)
