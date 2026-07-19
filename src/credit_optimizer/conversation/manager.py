"""
Conversation Manager

Manages multi-turn conversations with session persistence,
disambiguation handling, and profile building.
"""

import uuid
from typing import Optional, Dict
from datetime import datetime
import logging

from .session import ConversationSession, ConversationTurn
from .intent_extractor import IntentExtractor, ExtractedIntent
from .profile_builder import ProfileBuilder, InferredUserProfile
from ..reasoning.models import QueryIntent, QueryType

logger = logging.getLogger(__name__)


class DisambiguationContext:
    """Context for pending disambiguation."""
    
    def __init__(
        self,
        ambiguous_term: str,
        candidate_card_ids: list[str],
        original_query: str,
        original_intent: QueryIntent,
    ):
        self.ambiguous_term = ambiguous_term
        self.candidate_card_ids = candidate_card_ids
        self.original_query = original_query
        self.original_intent = original_intent
        self.attempts = 0
        self.max_attempts = 2


class ConversationManager:
    """
    Manages conversation sessions and coordinates intent extraction
    and profile building.
    """
    
    def __init__(self):
        """Initialize conversation manager."""
        self.intent_extractor = IntentExtractor()
        self.profile_builder = ProfileBuilder()
        
        # In-memory session store (in production, use database)
        self._sessions: Dict[str, ConversationSession] = {}
        self._disambiguation_contexts: Dict[str, DisambiguationContext] = {}
    
    def create_session(self, user_id: str) -> ConversationSession:
        """
        Create a new conversation session.
        
        Args:
            user_id: User identifier
            
        Returns:
            New conversation session
        """
        session_id = str(uuid.uuid4())
        session = ConversationSession(
            session_id=session_id,
            user_id=user_id,
        )
        self._sessions[session_id] = session
        
        logger.info(f"Created new session: {session_id} for user: {user_id}")
        return session
    
    def get_session(self, session_id: str) -> Optional[ConversationSession]:
        """
        Retrieve an existing session.
        
        Args:
            session_id: Session identifier
            
        Returns:
            Session if found, None otherwise
        """
        return self._sessions.get(session_id)
    
    def get_or_create_session(
        self,
        user_id: str,
        session_id: Optional[str] = None,
    ) -> ConversationSession:
        """
        Get existing session or create new one.
        
        Args:
            user_id: User identifier
            session_id: Optional session identifier
            
        Returns:
            Conversation session
        """
        if session_id:
            session = self.get_session(session_id)
            if session:
                return session
        
        return self.create_session(user_id)
    
    async def process_turn(
        self,
        session: ConversationSession,
        user_message: str,
    ) -> tuple[QueryIntent, ConversationSession]:
        """
        Process a conversation turn.
        
        Handles:
        1. Disambiguation resolution (if pending)
        2. Profile extraction and merging
        3. Intent extraction
        4. Session history update
        
        Args:
            session: Current conversation session
            user_message: User's message
            
        Returns:
            Tuple of (query_intent, updated_session)
        """
        # Check for pending disambiguation
        if session.session_id in self._disambiguation_contexts:
            resolved_intent = await self._handle_disambiguation_response(
                session, user_message
            )
            if resolved_intent:
                # Disambiguation resolved, proceed with original query
                return resolved_intent, session
        
        # Extract profile signals from this turn
        session.profile = await self.profile_builder.extract_from_prompt(
            user_message,
            session.profile,
        )
        
        # Extract intent
        extracted_intent = await self.intent_extractor.extract(
            user_message,
            session.history,
        )
        
        # Convert to QueryIntent
        query_intent = self._convert_to_query_intent(extracted_intent, session)
        
        # Add turn to history
        session.add_turn(role="user", content=user_message)
        
        logger.info(
            f"Processed turn for session {session.session_id}",
            extra={
                "query_type": query_intent.query_type,
                "profile_turns": session.profile.inferred_from_turns,
            }
        )
        
        return query_intent, session
    
    def add_assistant_response(
        self,
        session: ConversationSession,
        response: str,
        recommended_card_id: Optional[str] = None,
    ) -> ConversationSession:
        """
        Add assistant response to session history.
        
        Args:
            session: Current session
            response: Assistant's response text
            recommended_card_id: Card ID if recommendation was made
            
        Returns:
            Updated session
        """
        session.add_turn(role="assistant", content=response)
        
        if recommended_card_id:
            session.last_recommendation_card_id = recommended_card_id
        
        return session
    
    def trigger_disambiguation(
        self,
        session: ConversationSession,
        ambiguous_term: str,
        candidate_card_ids: list[str],
        original_query: str,
        original_intent: QueryIntent,
    ) -> str:
        """
        Trigger disambiguation dialog.
        
        Args:
            session: Current session
            ambiguous_term: The ambiguous term (e.g., "Regalia")
            candidate_card_ids: List of possible card IDs
            original_query: Original user query
            original_intent: Original query intent
            
        Returns:
            Clarification question for user
        """
        context = DisambiguationContext(
            ambiguous_term=ambiguous_term,
            candidate_card_ids=candidate_card_ids,
            original_query=original_query,
            original_intent=original_intent,
        )
        
        self._disambiguation_contexts[session.session_id] = context
        
        # Generate clarification question
        if len(candidate_card_ids) <= 3:
            # List specific options
            options = "\n".join(
                f"{i+1}. {card_id.replace('_', ' ').title()}"
                for i, card_id in enumerate(candidate_card_ids)
            )
            return f"""I found multiple cards matching "{ambiguous_term}". Which one do you mean?

{options}

Please specify by number or name."""
        else:
            # Too many options, ask for more details
            return f"""I found {len(candidate_card_ids)} cards matching "{ambiguous_term}". 
Could you be more specific? For example, mention the issuer (HDFC, Axis, etc.) or card tier (Gold, Platinum, etc.)."""
    
    async def _handle_disambiguation_response(
        self,
        session: ConversationSession,
        user_message: str,
    ) -> Optional[QueryIntent]:
        """
        Handle user's response to disambiguation question.
        
        Args:
            session: Current session
            user_message: User's clarification response
            
        Returns:
            Resolved QueryIntent if successful, None if still ambiguous
        """
        context = self._disambiguation_contexts.get(session.session_id)
        if not context:
            return None
        
        context.attempts += 1
        
        # Try to match user response to candidate cards
        user_lower = user_message.lower()
        
        # Check for numeric selection (1, 2, 3, etc.)
        for i, card_id in enumerate(context.candidate_card_ids):
            if str(i + 1) in user_message:
                # User selected by number
                resolved_intent = context.original_intent
                resolved_intent.specific_card_ids = [card_id]
                del self._disambiguation_contexts[session.session_id]
                logger.info(f"Disambiguation resolved to: {card_id}")
                return resolved_intent
        
        # Check for card name match
        for card_id in context.candidate_card_ids:
            card_name_parts = card_id.replace('_', ' ').lower().split()
            if any(part in user_lower for part in card_name_parts if len(part) > 3):
                # User mentioned a specific variant
                resolved_intent = context.original_intent
                resolved_intent.specific_card_ids = [card_id]
                del self._disambiguation_contexts[session.session_id]
                logger.info(f"Disambiguation resolved to: {card_id}")
                return resolved_intent
        
        # Still ambiguous
        if context.attempts >= context.max_attempts:
            # Give up, use first candidate
            resolved_intent = context.original_intent
            resolved_intent.specific_card_ids = [context.candidate_card_ids[0]]
            del self._disambiguation_contexts[session.session_id]
            logger.warning(
                f"Disambiguation failed after {context.attempts} attempts, "
                f"defaulting to: {context.candidate_card_ids[0]}"
            )
            return resolved_intent
        
        # Ask again with more specific options
        return None
    
    def _convert_to_query_intent(
        self,
        extracted_intent: ExtractedIntent,
        session: ConversationSession,
    ) -> QueryIntent:
        """
        Convert ExtractedIntent to QueryIntent.
        
        Maps the simple intent extraction to the full query intent model
        used by the orchestrator.
        
        Args:
            extracted_intent: Intent from intent extractor
            session: Current session for context
            
        Returns:
            QueryIntent for orchestrator
        """
        # Determine query type
        if extracted_intent.is_comparison:
            query_type = QueryType.CARD_COMPARISON
        elif extracted_intent.is_about_milestone:
            query_type = QueryType.MILESTONE_ADVICE
        elif extracted_intent.is_about_devaluation:
            query_type = QueryType.DEVALUATION_IMPACT
        elif extracted_intent.is_broad_recommendation:
            # Generic "best card?" query: gather profile before recommending.
            query_type = QueryType.BROAD_RECOMMENDATION
        elif extracted_intent.intent_type == "recommendation":
            query_type = QueryType.TRANSACTION_OPTIMIZATION
        else:
            query_type = QueryType.UNKNOWN
        
        # Build QueryIntent
        return QueryIntent(
            query_type=query_type,
            specific_card_ids=extracted_intent.mentioned_card_ids,
            include_held_cards_only=(
                len(extracted_intent.mentioned_card_ids) == 0 and
                len(session.profile.held_card_ids) > 0
            ),
            extraction_confidence=0.8,  # Default confidence
        )
    
    def get_session_summary(self, session: ConversationSession) -> Dict:
        """
        Get a summary of the session state.
        
        Args:
            session: Session to summarize
            
        Returns:
            Dictionary with session summary
        """
        return {
            "session_id": session.session_id,
            "user_id": session.user_id,
            "turn_count": len(session.history),
            "profile_completeness": self._compute_profile_completeness(session.profile),
            "held_cards": session.profile.held_card_ids,
            "last_recommendation": session.last_recommendation_card_id,
            "has_pending_disambiguation": session.session_id in self._disambiguation_contexts,
        }
    
    def _compute_profile_completeness(self, profile: InferredUserProfile) -> float:
        """
        Compute how complete the user profile is.
        
        Args:
            profile: User profile
            
        Returns:
            Completeness score 0.0-1.0
        """
        fields_present = 0
        total_fields = 8
        
        if profile.monthly_income_inr:
            fields_present += 1
        if profile.spend_patterns:
            fields_present += 1
        if profile.travels_internationally:
            fields_present += 1
        if profile.held_card_ids:
            fields_present += 1
        if profile.persona_hint:
            fields_present += 1
        if profile.monthly_spend_inr:
            fields_present += 1
        if profile.preferred_airlines:
            fields_present += 1
        if profile.international_trips_per_year > 0:
            fields_present += 1
        
        return fields_present / total_fields
    
    def clear_session(self, session_id: str) -> bool:
        """
        Clear a session from memory.
        
        Args:
            session_id: Session to clear
            
        Returns:
            True if session was found and cleared
        """
        if session_id in self._sessions:
            del self._sessions[session_id]
            if session_id in self._disambiguation_contexts:
                del self._disambiguation_contexts[session_id]
            logger.info(f"Cleared session: {session_id}")
            return True
        return False


# Made with Bob