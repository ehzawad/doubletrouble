#!/usr/bin/env python3
"""
Interactive chat script for testing EC Bot with proper conversation history management

This script maintains conversation state and properly passes message history
to test multi-turn conversations and form interruption logic.
"""

import argparse
import json
import os
import sys
from typing import Dict, Optional

import requests

try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel
except ImportError:  # FastAPI isn't needed for CLI usage
    FastAPI = None
    HTTPException = None
    BaseModel = None

# BASE_URL = "http://localhost:8002/ec_bot/"
BASE_URL = os.environ.get("EC_BOT_URL", "http://172.16.16.100:8002/ec_bot/")
API_BASE_URL = BASE_URL
DEFAULT_API_HOST = "127.0.0.1"
DEFAULT_API_PORT = 9000

class ChatSession:
    """Manages a chat session with conversation history"""

    def __init__(self, chat_id="interactive_test", base_url: Optional[str] = None):
        self.chat_id = chat_id
        self.messages = []  # Conversation history
        self.request_count = 0
        self.base_url = base_url or BASE_URL

    def send_message(self, user_input, *, verbose=True, raise_on_error=False):
        """Send a message and update conversation history"""
        self.request_count += 1

        if verbose:
            print(f"\n{'='*80}")
            print(f"REQUEST #{self.request_count}")
            print(f"{'='*80}")
            print(f"You: {user_input}")

        try:
            response = requests.post(
                self.base_url,
                params={"_skip_fraction_handling": "false"},
                json={
                    "question": user_input,
                    "messages": json.dumps(self.messages, ensure_ascii=False),
                    "chat_id": self.chat_id
                },
                timeout=30
            )
            response.raise_for_status()

            data = response.json()
            self.messages = json.loads(data['messages'])

            if verbose:
                print(f"\nBot: {data['response']}")
                print(f"\n{'─'*80}")
                print(f"Tag: {data['response_tag']}")
                print(f"Probability: {data.get('probability', 0):.3f}")
                print(f"Time: {data.get('time_taken', 0):.2f}s")

                # Show form metadata if present
                if self.messages:
                    last_msg = self.messages[-1]
                    if last_msg.get('role') == 'assistant':
                        metadata = {
                            k: v for k, v in last_msg.items()
                            if k in ['country_question_asked', 'country_interruption_counter',
                                    'form_retry', 'form_completed', 'form_cancelled']
                        }
                        if metadata:
                            print(f"Form Metadata: {metadata}")

                print(f"{'─'*80}")
                print(f"History: {len(self.messages)} messages")

            return data

        except requests.exceptions.ConnectionError as exc:
            if verbose:
                print("\n[ERROR] Cannot connect to server")
                print("Make sure the server is running:")
                print("  uvicorn main:app --host 0.0.0.0 --port 8000")
            if raise_on_error:
                raise
            return {"error": "connection_error", "detail": str(exc)}
        except requests.exceptions.Timeout as exc:
            if verbose:
                print("\n[ERROR] Request timeout")
            if raise_on_error:
                raise
            return {"error": "timeout", "detail": str(exc)}
        except Exception as e:
            if verbose:
                print(f"\n[ERROR] {e}")
            if raise_on_error:
                raise
            return {"error": "unknown", "detail": str(e)}

    def show_history(self):
        """Display conversation history"""
        print(f"\n{'='*80}")
        print(f"CONVERSATION HISTORY ({len(self.messages)} messages)")
        print(f"{'='*80}")

        for i, msg in enumerate(self.messages, 1):
            role = "User" if msg['role'] == 'user' else "Bot"
            content = msg['content'][:100] + ("..." if len(msg['content']) > 100 else "")
            print(f"{i}. {role}: {content}")

            if msg['role'] == 'assistant' and 'tag' in msg:
                print(f"   Tag: {msg['tag']}")
                metadata = {k: v for k, v in msg.items()
                           if k in ['country_question_asked', 'country_interruption_counter',
                                   'form_retry', 'form_completed', 'form_cancelled']}
                if metadata:
                    print(f"   Metadata: {metadata}")

        print(f"{'='*80}")

    def reset(self, *, verbose=True):
        """Reset conversation history"""
        self.messages = []
        self.request_count = 0
        if verbose:
            print("\n[OK] Conversation reset")


# API helpers (thin wrapper over the existing ChatSession to expose a testing endpoint)
API_SESSIONS: Dict[str, ChatSession] = {}


if BaseModel is not None:
    class ChatRequest(BaseModel):
        message: str
        chat_id: Optional[str] = "api_test"
        reset: Optional[bool] = False


def get_api_session(chat_id: str, base_url: Optional[str] = None) -> ChatSession:
    """Return a reusable ChatSession for the given chat_id."""
    url = base_url or API_BASE_URL
    session = API_SESSIONS.get(chat_id)

    if session is None or session.base_url != url:
        session = ChatSession(chat_id=chat_id, base_url=url)
        API_SESSIONS[chat_id] = session

    return session


def create_api_app(base_url: Optional[str] = None):
    """Create a FastAPI app that proxies messages to the EC Bot endpoint."""
    if FastAPI is None or HTTPException is None or BaseModel is None:
        raise RuntimeError("FastAPI is not installed. Install fastapi to use API mode.")

    api_base = base_url or API_BASE_URL

    app = FastAPI(title="EC Bot Interactive Tester", version="0.1.0")

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/chat")
    def chat(request: ChatRequest):
        session = get_api_session(request.chat_id or "api_test", base_url=api_base)

        if request.reset:
            session.reset(verbose=False)

        try:
            result = session.send_message(
                request.message,
                verbose=False,
                raise_on_error=True
            )
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Failed to reach EC Bot: {exc}") from exc

        if not isinstance(result, dict) or "response" not in result:
            raise HTTPException(status_code=500, detail="EC Bot returned an empty response")

        return {
            "chat_id": session.chat_id,
            "response": result.get("response"),
            "response_tag": result.get("response_tag"),
            "probability": result.get("probability"),
            "time_taken": result.get("time_taken"),
            "history": session.messages,
            "history_length": len(session.messages),
            "request_count": session.request_count,
            "raw": result,
        }

    @app.get("/history/{chat_id}")
    def history(chat_id: str):
        session = get_api_session(chat_id, base_url=api_base)
        return {
            "chat_id": chat_id,
            "history": session.messages,
            "request_count": session.request_count,
        }

    @app.post("/reset/{chat_id}")
    def reset(chat_id: str):
        session = get_api_session(chat_id, base_url=api_base)
        session.reset(verbose=False)
        return {"chat_id": chat_id, "status": "reset"}

    return app


# Expose a module-level app so uvicorn can run `scripts.interactive_chat:api_app`
api_app = create_api_app() if FastAPI is not None else None


def print_help():
    """Print help message"""
    print("""
╔════════════════════════════════════════════════════════════════════════════╗
║                   EC Bot Interactive Chat Tester                           ║
╚════════════════════════════════════════════════════════════════════════════╝

Commands:
  /help       - Show this help message
  /history    - Show conversation history
  /reset      - Reset conversation (clear history)
  /quit       - Exit the chat

  Just type your question in Bengali to chat with the bot!

Test Scenarios:
  1. Form Start:
     কোন কোন দেশে প্রবাসী ভোটার নিবন্ধন করা হয়?

  2. Form Interruption (repeat above question 2-3 times to see counter increment)

  3. Provide Country:
     কানাডা

  4. Direct Address Query:
     আমি Malaysia দেশে থাকি। ভোটার / এনআইডি নিবন্ধনের জন্য ঠিকানা প্রয়োজন।

API Mode:
  python scripts/interactive_chat.py --mode api --port 9000
  POST http://localhost:9000/chat {"message": "...", "chat_id": "demo"}
  GET  http://localhost:9000/history/demo
  POST http://localhost:9000/reset/demo
  (override upstream with --ec-url or EC_BOT_URL)

""")


def main(base_url: str):
    """Main interactive loop"""
    print_help()

    # Check if server is running
    try:
        base_root = base_url.split("/ec_bot")[0].rstrip("/") + "/"
        requests.get(base_root, timeout=2)
    except Exception:
        print(f"[WARN] Server may not be running at {base_url}")
        print("Start server with: uvicorn main:app --host 0.0.0.0 --port 8000\n")

    # Create chat session
    session = ChatSession(base_url=base_url)

    print("[OK] Chat session started. Type your message or /help for commands.\n")

    # Main loop
    while True:
        try:
            # Get user input
            user_input = input("You: ").strip()

            if not user_input:
                continue

            # Handle commands
            if user_input.startswith('/'):
                cmd = user_input.lower()

                if cmd == '/quit' or cmd == '/exit':
                    print("\nGoodbye!")
                    break

                elif cmd == '/help':
                    print_help()

                elif cmd == '/history':
                    session.show_history()

                elif cmd == '/reset':
                    session.reset()

                else:
                    print(f"[ERROR] Unknown command: {user_input}")
                    print("Type /help for available commands")

                continue

            # Send message to bot
            session.send_message(user_input)

        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break

        except EOFError:
            print("\n\nGoodbye!")
            break


def run_api_server(host: str, port: int, base_url: str):
    """Start a small FastAPI server that proxies to the EC Bot endpoint."""
    if api_app is None:
        print("[ERROR] FastAPI is not installed. Install dependencies to use API mode.")
        sys.exit(1)

    try:
        import uvicorn
    except ImportError:
        print("[ERROR] uvicorn is not installed. Install requirements.txt to run API mode.")
        sys.exit(1)

    app = create_api_app(base_url=base_url)
    print(f"[OK] Starting test API on http://{host}:{port} (upstream: {base_url})")
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Interactive EC Bot tester (CLI or helper API)")
    parser.add_argument(
        "--mode",
        choices=["cli", "api"],
        default="cli",
        help="Run interactive terminal chat (cli) or expose a small helper API (api)",
    )
    parser.add_argument(
        "--host",
        default=DEFAULT_API_HOST,
        help="Host to bind in API mode (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_API_PORT,
        help="Port to bind in API mode (default: 9000)",
    )
    parser.add_argument(
        "--ec-url",
        default=BASE_URL,
        help="EC Bot endpoint (default: env EC_BOT_URL or http://localhost:8002/ec_bot/)",
    )
    args = parser.parse_args()

    API_BASE_URL = args.ec_url  # type: ignore

    if args.mode == "api":
        run_api_server(args.host, args.port, args.ec_url)
    else:
        print(f"[INFO] Using EC Bot endpoint: {args.ec_url}")
        main(args.ec_url)
