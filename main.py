import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel
from pydantic_ai import Agent, RunContext
from pydantic_ai.messages import ModelMessage
from pydantic_ai.usage import UsageLimits

load_dotenv()


@dataclass
class UserSession:
    flashcards: List[Dict[str, str]] = field(default_factory=list)
    history: List[ModelMessage] = field(default_factory=list)

db: Dict[str, UserSession] = {}

@dataclass
class Deps:
    session: UserSession


agent = Agent(
    os.getenv("MODEL", "openai:gpt-4o"),
    deps_type=Deps,
    system_prompt="Jesteś nauczycielem angielskiego. Pomagaj użytkownikowi i zarządzaj jego fiszkami."
)

@agent.tool
def add_flashcard(ctx: RunContext[Deps], word: str, translation: str) -> str:
    """Dodaje nową fiszkę do pamięci (5 pkt)."""
    ctx.deps.session.flashcards.append({"word": word, "translation": translation})
    return f"Zapisano fiszkę: {word} - {translation}"

@agent.tool
def get_flashcards(ctx: RunContext[Deps]) -> str:
    """Iteruje po kolekcji fiszek i zwraca je (10 pkt)."""
    if not ctx.deps.session.flashcards:
        return "Nie masz jeszcze żadnych fiszek."
    
    output = "Twoje fiszki:\n"
    for idx, card in enumerate(ctx.deps.session.flashcards, 1):
        output += f"{idx}. {card['word']} -> {card['translation']}\n"
    return output


app = FastAPI()

class ChatRequest(BaseModel):
    user_id: str
    message: str

@app.post("/chat")
async def chat(request: ChatRequest):
    if request.user_id not in db:
        db[request.user_id] = UserSession()
    
    session = db[request.user_id]
    
    limits = UsageLimits(request_limit=5, total_tokens_limit=2000)
    
    result = await agent.run(
        request.message,
        deps=Deps(session=session),
        message_history=session.history[-10:],
        usage_limits=limits
    )
    
    session.history.extend(result.new_messages())
    
    return {"response": result.data}

@app.get("/")
def read_root():
    return {"status": "English Learning Agent is running"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8090)