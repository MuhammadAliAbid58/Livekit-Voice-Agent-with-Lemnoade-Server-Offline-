import asyncio
import re

import aiohttp
from livekit import agents
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    APIConnectOptions,
    llm,
    tts,
    utils,
)
from livekit.agents.beta.tools import EndCallTool
from livekit.plugins import openai


# ==============================================================================
# Custom TTS Adapter for Kokoro (Raw PCM Streamer)
# ==============================================================================
class LemonadeTTS(tts.TTS):
    def __init__(self):
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False),
            sample_rate=24000,
            num_channels=1,
        )

    def synthesize(
        self,
        text: str,
        *,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> "LemonadeTTSStream":
        return LemonadeTTSStream(tts=self, input_text=text, conn_options=conn_options)


class LemonadeTTSStream(tts.ChunkedStream):
    def __init__(
        self, *, tts: tts.TTS, input_text: str, conn_options: APIConnectOptions
    ):
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options)

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        url = "http://localhost:13305/v1/audio/speech"
        headers = {
            "Authorization": "Bearer local-dev",
            "Content-Type": "application/json",
        }
        payload = {
            "model": "kokoro-v1",
            "input": self._input_text,
            "voice": "alloy",
            "response_format": "pcm",
        }

        async with aiohttp.ClientSession() as session:
            async with session.post(
                url,
                headers=headers,
                json=payload,
                timeout=aiohttp.ClientTimeout(
                    total=30, sock_connect=self._conn_options.timeout
                ),
            ) as response:
                response.raise_for_status()

                output_emitter.initialize(
                    request_id=utils.shortuuid(),
                    sample_rate=24000,
                    num_channels=1,
                    mime_type="audio/pcm",
                )

                async for chunk in response.content.iter_chunked(4096):
                    if chunk:
                        output_emitter.push(chunk)


# ==============================================================================
# STT hallucination filter (Whisper-tiny bracket tokens: [BLANK_AUDIO], [Music], etc.)
# ==============================================================================
HALLUCINATION_PATTERN = re.compile(
    r"^\s*(\[(blank_audio|music|laughter|silence|noise|applause|inaudible)\]\s*)+$",
    re.IGNORECASE,
)


def is_hallucinated_transcript(text: str) -> bool:
    return bool(text) and bool(HALLUCINATION_PATTERN.match(text.strip()))


# ==============================================================================
# LiveKit Core App Setup
# ==============================================================================
server = agents.AgentServer()


@server.rtc_session
async def entrypoint(ctx: agents.JobContext):
    print(f"Connecting to room session: {ctx.room.name}")
    await ctx.connect()

    local_stt = openai.STT(
        base_url="http://localhost:13305/v1", api_key="local-dev", model="Whisper-Tiny"
    )
    local_llm = openai.LLM(
        base_url="http://localhost:13305/v1",
        api_key="local-dev",
        model="LFM2.5-1.2B-Instruct-GGUF",
    )
    local_tts = LemonadeTTS()

    # Tuned VAD: less sensitive to background noise / short blips.
    vad = agents.inference.VAD(
        min_speech_duration=0.15,  # ignore very short noise blips
        min_silence_duration=0.4,  # wait a bit longer before ending a turn
        activation_threshold=0.65,  # require more confident speech signal
        prefix_padding_duration=0.3,
    )

    session = agents.AgentSession(
        vad=vad,
        stt=local_stt,
        llm=local_llm,
        tts=local_tts,
    )

    # Drop STT hallucination artifacts (Whisper emitting bracket tokens on
    # silence/noise) so they never pollute the chat context or trigger replies.
    # conversation_item_added can fire for ChatMessage, FunctionCall,
    # FunctionCallOutput, or AgentHandoff items -- only ChatMessage has `.role`.
    @session.on("conversation_item_added")
    def _filter_hallucinations(ev):
        item = ev.item
        if not isinstance(item, llm.ChatMessage):
            return
        if item.role != "user":
            return
        text = item.text_content or ""
        if is_hallucinated_transcript(text):
            try:
                session.chat_ctx.items.remove(item)
            except (ValueError, AttributeError):
                pass

    agent = agents.Agent(
        instructions=(
            "You are a helpful local voice assistant. Respond concisely and cleanly. "
            "When the user says goodbye, thanks you and indicates they are done, "
            "or otherwise signals the conversation is over, say a brief warm "
            "farewell and end the call."
        ),
        tools=[
            EndCallTool(
                delete_room=True,
                end_instructions="say a short, warm goodbye to the user",
            )
        ],
    )

    await session.start(agent=agent, room=ctx.room)
    await session.generate_reply(
        instructions="Say hello warmly and confirm your local pipeline is running."
    )


if __name__ == "__main__":
    agents.cli.run_app(server)
