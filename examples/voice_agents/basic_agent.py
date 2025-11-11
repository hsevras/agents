import logging
import asyncio  # <--- IMPORT ADDED
from dotenv import load_dotenv
from livekit import rtc
from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    JobProcess,
    MetricsCollectedEvent,
    RoomInputOptions,
    RoomOutputOptions,
    RunContext,
    WorkerOptions,
    cli,
    metrics,
)
from livekit.agents.llm import function_tool
from livekit.plugins import silero
from livekit.plugins.turn_detector.multilingual import MultilingualModel
from agents.extensions.interrupt_handler.livekit_interrupt_handler import InterruptHandler

# uncomment to enable Krisp background voice/noise cancellation
# from livekit.plugins import noise_cancellation

logger = logging.getLogger("basic-agent")

load_dotenv()


class MyAgent(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions="Your name is Kelly. You would interact with users via voice."
            "with that in mind keep your responses concise and to the point."
            "do not use emojis, asterisks, markdown, or other special characters in your responses."
            "You are curious and friendly, and have a sense of humor."
            "you will speak english to the user",
        )

    async def on_enter(self):
        # when the agent is added to the session, it'll generate a reply
        # according to its instructions
        self.session.generate_reply()

    # all functions annotated with @function_tool will be passed to the LLM when this
    # agent is active
    @function_tool
    async def lookup_weather(
        self, context: RunContext, location: str, latitude: str, longitude: str
    ):
        """Called when the user asks for weather related information.
        Ensure the user's location (city or region) is provided.
        When given a location, please estimate the latitude and longitude of the location and
        do not ask the user for them.

        Args:
            location: The location they are asking for
            latitude: The latitude of the location, do not ask user for it
            longitude: The longitude of the location, do not ask user for it
        """

        logger.info(f"Looking up weather for {location}")

        return "sunny with a temperature of 70 degrees."


def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()


async def entrypoint(ctx: JobContext):
    # each log entry will include these fields
    ctx.log_context_fields = {
        "room": ctx.room.name,
    }
    session = AgentSession(
        # Speech-to-text (STT) ...
        stt="assemblyai/universal-streaming:en",
        # A Large Language Model (LLM) ...
        llm="openai/gpt-4.1-mini",
        # Text-to-speech (TTS) ...
        tts="cartesia/sonic-2:9626c31c-bec5-4cca-baa8-f8ba9e84c8bc",
        # VAD and turn detection ...
        turn_detection=MultilingualModel(),
        vad=ctx.proc.userdata["vad"],
        # allow the LLM to generate a response ...
        preemptive_generation=True,
        # sometimes background noise ...
        resume_false_interruption=False,
        false_interruption_timeout=1.0,
    )

    #
    # ---- START OF ADDED CODE ----
    #
    logger.info("Initializing InterruptHandler...")

    def is_agent_speaking_callback():
        return session.is_playing

    def on_agent_stop_callback():
        session.stop_speech()

    handler = InterruptHandler(
        is_agent_speaking_cb=is_agent_speaking_callback,
        on_agent_stop_cb=on_agent_stop_callback,
        ignored_words=['uh', 'umm', 'hmm', 'haan'],
        command_keywords=['stop', 'wait', 'pause', 'hold on']
    )
    logger.info("InterruptHandler initialized.")

    # This is the async helper function that will process the transcripts
    async def process_stt_data(transcripts: list[rtc.Transcription]):
        for transcript in transcripts:
            if not transcript.text:
                continue

            asr_event = {
                "text": transcript.text,
                "confidence": transcript.confidence,
                "is_final": transcript.is_final
            }
            await handler.handle_asr_event(asr_event)

    # This is the SYNCHRONOUS callback that the event listener expects
    @session.on("stt_data")
    def on_stt_data_sync(transcripts: list[rtc.Transcription]):
        # Launch the async helper function as a new task
        asyncio.create_task(process_stt_data(transcripts))

    #
    # ---- END OF ADDED CODE ----
    #

    # log metrics as they are emitted...
    usage_collector = metrics.UsageCollector()

    @session.on("metrics_collected")
    def _on_metrics_collected(ev: MetricsCollectedEvent):
        metrics.log_metrics(ev.metrics)
        usage_collector.collect(ev.metrics)

    async def log_usage():
        summary = usage_collector.get_summary()
        logger.info(f"Usage: {summary}")

    ctx.add_shutdown_callback(log_usage)

    await session.start(
        agent=MyAgent(),
        room=ctx.room,
        room_input_options=RoomInputOptions(
            # ...
        ),
        room_output_options=RoomOutputOptions(transcription_enabled=True),
    )


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm))