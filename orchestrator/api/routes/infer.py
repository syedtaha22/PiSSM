"""
The generation route.
"""

from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse

from orchestrator.api.generation import GenerationService
from orchestrator.api.schemas import InferSubmission


def register_infer_route(app: FastAPI, generation: GenerationService, metrics) -> None:
    """
    Add POST /infer.

    Parameters
    ----------
    app : FastAPI
        The application.
    generation : GenerationService
        Runs the generations.
    metrics : Metrics
        Metrics registry.
    """

    @app.post("/infer")
    async def infer(submission: InferSubmission):
        """
        Generate text with a registered model.

        Loads the model on demand if it was not preloaded. With stream
        set, returns application/x-ndjson with one line per piece of
        text and a final result line. Errors raised before the stream
        starts use ordinary HTTP status codes, later ones are reported
        inside the stream.

        Raises
        ------
        HTTPException
            404 unknown model, 413 prompt too long, 429 too many
            concurrent generations, 502 or 504 pipeline failure, 503 no
            workers, 400 other load errors.
        """
        if not submission.stream:
            return await run_in_threadpool(generation.run_inference, submission)
        state, ids, params = await run_in_threadpool(generation.prepare, submission)
        generation.acquire_slot()
        metrics.inc("pissm_requests_total", mode="stream")
        return StreamingResponse(
            generation.stream_inference(state, ids, params, submission.stop),
            media_type="application/x-ndjson",
        )
