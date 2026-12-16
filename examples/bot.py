"""A voice bot with a face. Run it with Pipecat's runner:

    pip install pipecat-callyourai "pipecat-ai[webrtc,daily,runner,soniox,openrouter,silero]"
    python bot.py                 # then open http://localhost:7860
    python bot.py -t daily        # in a Daily room

Environment: CALLYOURAI_API_KEY, CALLYOURAI_AVATAR_ID, SONIOX_API_KEY, OPENROUTER_API_KEY.
Written for pipecat-ai 1.18.
"""

import os

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import LLMRunFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair, LLMUserAggregatorParams
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.openrouter.llm import OpenRouterLLMService
from pipecat.services.soniox.stt import SonioxSTTService
from pipecat.services.soniox.tts import SonioxTTSService
from pipecat.transports.base_transport import TransportParams
from pipecat.transports.daily.transport import DailyParams
from pipecat.workers.runner import WorkerRunner

from pipecat_callyourai import CallyouraiVideoService

VIDEO = {"audio_in_enabled": True, "audio_out_enabled": True, "video_out_enabled": True, "video_out_is_live": True,
         "video_out_width": 384, "video_out_height": 384}  # fmt: skip
transport_params = {"webrtc": lambda: TransportParams(**VIDEO), "daily": lambda: DailyParams(**VIDEO)}


async def bot(runner_args: RunnerArguments):
    transport = await create_transport(runner_args, transport_params)
    context = LLMContext()
    llm = OpenRouterLLMService(
        api_key=os.environ["OPENROUTER_API_KEY"],
        settings=OpenRouterLLMService.Settings(
            system_instruction="You are a friendly assistant in a video call. "
            "Keep answers to one or two spoken sentences."
        ),
    )
    aggregators = LLMContextAggregatorPair(
        context, user_params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer())
    )
    pipeline = Pipeline([
        transport.input(),
        SonioxSTTService(api_key=os.environ["SONIOX_API_KEY"]),
        aggregators.user(),
        llm,
        SonioxTTSService(api_key=os.environ["SONIOX_API_KEY"]),
        CallyouraiVideoService(avatar_id=os.environ["CALLYOURAI_AVATAR_ID"]),
        transport.output(),
        aggregators.assistant(),
    ])  # fmt: skip
    worker = PipelineWorker(pipeline)

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        context.add_message({"role": "user", "content": "Greet me in one sentence."})
        await worker.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        await worker.cancel()

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(worker)
    await runner.run()


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
