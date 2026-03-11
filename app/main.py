"""
FastAPI server that bridges the web client with ADK streaming agent.
Based on the ADK bidi-streaming demo architecture.
"""
import asyncio
import base64
import json
import os
import traceback
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from google.adk.agents import Agent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.streaming import LiveRequestQueue, StreamingMode
from google.adk.runners import RunConfig
from google.genai import types

# Import your agent
from interview_agent.agent import root_agent

app = FastAPI()

# Serve static files
STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Session management
session_service = InMemorySessionService()
APP_NAME = "interview_coach"

# Active sessions tracker
active_sessions: dict = {}


@app.get("/")
async def serve_index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.websocket("/ws/{session_id}")
async def websocket_endpoint(websocket: WebSocket, session_id: str):
    await websocket.accept()
    print(f"Client connected: {session_id}")

    # Create or retrieve session
    session = session_service.create_session(
        app_name=APP_NAME,
        user_id=session_id,
        session_id=session_id,
    )

    # Create runner
    runner = Runner(
        agent=root_agent,
        app_name=APP_NAME,
        session_service=session_service,
    )

    # Create the live request queue for bidirectional streaming
    live_request_queue = LiveRequestQueue()

    # Configure streaming
    run_config = RunConfig(
        streaming_mode=StreamingMode.BIDI,
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(
                    voice_name="Orus"  # Professional male voice
                )
            )
        ),
        response_modalities=["AUDIO"],
    )

    async def handle_agent_events():
        """Process events from the agent and send to client."""
        try:
            async for event in runner.run_live(
                session=session,
                live_request_queue=live_request_queue,
                run_config=run_config,
            ):
                if event.content and event.content.parts:
                    for part in event.content.parts:
                        # Handle audio output
                        if hasattr(part, 'inline_data') and part.inline_data:
                            audio_b64 = base64.b64encode(
                                part.inline_data.data
                            ).decode('utf-8')
                            await websocket.send_json({
                                "type": "audio",
                                "data": audio_b64
                            })
                        # Handle text output
                        elif hasattr(part, 'text') and part.text:
                            await websocket.send_json({
                                "type": "text",
                                "data": part.text
                            })

                # Handle turn completion
                if event.turn_complete:
                    await websocket.send_json({"type": "turn_complete"})

                # Handle interruption
                if event.interrupted:
                    await websocket.send_json({"type": "interrupted"})

        except Exception as e:
            print(f"Agent event error: {e}")
            traceback.print_exc()

    async def handle_client_messages():
        """Process messages from the client and forward to agent."""
        try:
            while True:
                data = await websocket.receive_json()

                if data["type"] == "audio":
                    # Decode base64 audio and send to agent
                    audio_bytes = base64.b64decode(data["data"])
                    live_request_queue.send_realtime(
                        types.Blob(
                            mime_type="audio/pcm;rate=16000",
                            data=audio_bytes,
                        )
                    )

                elif data["type"] == "text":
                    # Send text message to agent
                    live_request_queue.send_content(
                        types.Content(
                            role="user",
                            parts=[types.Part(text=data["data"])]
                        )
                    )

        except WebSocketDisconnect:
            print(f"Client disconnected: {session_id}")
        except Exception as e:
            print(f"Client message error: {e}")
            traceback.print_exc()

    # Run both tasks concurrently
    agent_task = asyncio.create_task(handle_agent_events())
    client_task = asyncio.create_task(handle_client_messages())

    try:
        await asyncio.gather(agent_task, client_task)
    except Exception:
        agent_task.cancel()
        client_task.cancel()
    finally:
        live_request_queue.close()
        print(f"Session ended: {session_id}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)