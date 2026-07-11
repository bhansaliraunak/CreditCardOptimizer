from pydantic import BaseModel
from typing import Optional
from .profile_builder import InferredUserProfile


class ConversationTurn(BaseModel):
    role: str    # "user" or "assistant"
    content: str


class ConversationSession(BaseModel):
    session_id: str
    user_id: str
    profile: InferredUserProfile = InferredUserProfile()
    history: list[ConversationTurn] = []
    last_recommendation_card_id: Optional[str] = None

    def add_turn(self, role: str, content: str):
        self.history.append(ConversationTurn(role=role, content=content))
        # Keep last 10 turns for context window management
        if len(self.history) > 10:
            self.history = self.history[-10:]

# Made with Bob
