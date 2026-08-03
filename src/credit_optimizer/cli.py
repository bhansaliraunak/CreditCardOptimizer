"""
Primary test interface. Run this to interact with the model.

Usage:
    poetry run optimize

The CLI maintains a session across turns so profile accumulates naturally.
"""

import asyncio
import uuid
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich import print as rprint

from credit_optimizer.reasoning.engine import ReasoningEngine
from credit_optimizer.conversation.session import ConversationSession
from credit_optimizer.conversation.profile_builder import InferredUserProfile

console = Console()


async def run_session():
    engine = ReasoningEngine()
    session = ConversationSession(
        session_id=str(uuid.uuid4()),
        user_id="cli_user",
        profile=InferredUserProfile(),
    )

    console.print(Panel.fit(
        "[bold green]Credit Card Optimization Model[/bold green]\n"
        "[dim]Describe your spending, needs, or ask about your cards.[/dim]\n"
        "[dim]Type 'quit' to exit. Type 'profile' to see inferred profile.[/dim]",
        title="Ready"
    ))

    while True:
        try:
            user_input = console.input("\n[bold cyan]You:[/bold cyan] ").strip()
        except (KeyboardInterrupt, EOFError):
            break

        if not user_input:
            continue
        if user_input.lower() == "quit":
            break
        if user_input.lower() == "profile":
            console.print(Panel(
                session.profile.model_dump_json(indent=2),
                title="[yellow]Inferred User Profile[/yellow]"
            ))
            continue

        with console.status("[dim]Retrieving card knowledge...[/dim]"):
            output = await engine.process(user_input, session)

        session = output.updated_session

        console.print("\n[bold magenta]Model:[/bold magenta]")
        console.print(Markdown(output.recommendation_text))

        if output.has_recent_update:
            console.print("[bold yellow]⚠ Note:[/bold yellow] This recommendation reflects a recent policy update.")

        if output.top_card_id:
            console.print(
                f"[dim]→ Recommended: {output.top_card_name} | "
                f"Confidence: {output.confidence} | "
                f"Sources: {len(output.source_citations)} chunks[/dim]"
            )
            continue

        # The engine returned a clarifying question — no card was resolved.
        # Keep prompting until the user names a card or provides enough profile
        # context for the engine to produce a recommendation.
        while output.top_card_id is None and not output.source_citations:
            try:
                follow_up = console.input("\n[bold cyan]You:[/bold cyan] ").strip()
            except (KeyboardInterrupt, EOFError):
                break

            if not follow_up:
                continue
            if follow_up.lower() == "quit":
                return
            if follow_up.lower() == "profile":
                console.print(Panel(
                    session.profile.model_dump_json(indent=2),
                    title="[yellow]Inferred User Profile[/yellow]"
                ))
                continue

            with console.status("[dim]Retrieving card knowledge...[/dim]"):
                output = await engine.process(follow_up, session)

            session = output.updated_session

            console.print("\n[bold magenta]Model:[/bold magenta]")
            console.print(Markdown(output.recommendation_text))

            if output.has_recent_update:
                console.print("[bold yellow]⚠ Note:[/bold yellow] This recommendation reflects a recent policy update.")

            if output.top_card_id:
                console.print(
                    f"[dim]→ Recommended: {output.top_card_name} | "
                    f"Confidence: {output.confidence} | "
                    f"Sources: {len(output.source_citations)} chunks[/dim]"
                )


def main():
    """Entry point for the CLI."""
    try:
        asyncio.run(run_session())
    except KeyboardInterrupt:
        console.print("\n[dim]Goodbye![/dim]")


if __name__ == "__main__":
    main()

# Made with Bob
