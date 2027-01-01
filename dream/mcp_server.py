"""Dream's MCP server — a thin client of the HTTP API over stdio.

The server exposes Dream to MCP-capable models. It has no logic of its own:
every tool is a thin call to the Dream HTTP API. It reads the API URL and
bearer credential from the environment or ``.env`` (``DREAM_API_URL`` /
``DREAM_API_PORT`` and ``DREAM_API_TOKEN``); the credential is only sent as a
Bearer header and never printed.

``generate_image`` returns the job id straight away. Its description tells the
calling model to end its turn and check later, because Dream is about to
unload the model that serves it in order to free memory for the image.
"""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer

from dream.cli import ApiClient, ApiError, _api_config


GENERATE_DESCRIPTION = (
    "Submit an image generation job to Dream. Returns a job id immediately; "
    "the image is made in the background. IMPORTANT: end your turn right away "
    "and check the job later with get_job — your own model is about to be "
    "unloaded to free memory for the image. Provide either a finished prompt "
    "(preferred) or a plain-language description. A description job may come "
    "back waiting_input with preference questions to ask the user before the "
    "image is made; answer them with answer_job."
)


UPSCALE_DESCRIPTION = (
    "Make a larger version of a finished image, by job id. The original stays "
    "as it is. Returns the id of a new job immediately. IMPORTANT: end your "
    "turn right away and check the job later with get_job — your own model is "
    "about to be unloaded to free memory. factor is 2 (default), 3 or 4."
)


REFERENCE_DESCRIPTION = (
    "Generate a new image guided by reference images, given as file paths. The "
    "first reference image is the edit source; up to 10 are allowed. Provide a "
    "prompt describing the edit. Returns the id of a new job immediately. "
    "IMPORTANT: end your turn right away and check the job later with get_job — "
    "your own model is about to be unloaded to free memory."
)


MODEL3D_DESCRIPTION = (
    "Generate a 3D asset (a textured GLB) with Pixal3D, from exactly one "
    "input: an image file path (image_path), a finished Dream image job to "
    "chain from (from_job), or a plain-language description (description). A "
    "description creates an image job first; the 3D asset follows when that "
    "image is done. texture=False skips the texture bake for a fast "
    "geometry-only draft. polygons=N reduces the asset to N triangles and "
    "keeps the full model; from_job may then also be a 3D job, which is "
    "reduced again in seconds. Returns a job id immediately. IMPORTANT: end your "
    "turn right away and check the job later with get_job — your own model is "
    "about to be unloaded to free memory."
)


def _call(fn, *args, **kwargs):
    """Run a client call, turning an API error into a structured result."""
    try:
        return fn(*args, **kwargs)
    except ApiError as exc:
        return {"error": f"API error {exc.status}: {exc.body}"}


def create_server(client: ApiClient) -> MCPServer:
    server = MCPServer(
        "dream",
        instructions=(
            "Dream generates images with MFlux and 3D assets with Pixal3D on "
            "this Mac. Submit a job with generate_image (or generate_3d_model) "
            "and check it later with get_job; never wait for the image in the "
            "same turn. A description job may pause waiting_input with "
            "preference questions; ask the user and answer them with "
            "answer_job."
        ),
    )

    @server.tool(name="generate_image", description=GENERATE_DESCRIPTION)
    def generate_image(prompt: str = "", description: str = "") -> dict:
        if prompt:
            return _call(client.submit, prompt=prompt)
        if description:
            return _call(client.submit, description=description)
        return {"error": "provide either prompt or description"}

    @server.tool(name="get_job", description=(
        "Get the status of a job. A finished job includes the file path. A "
        "description job may be waiting_input with a questions list; ask the "
        "user those questions and then call answer_job."
    ))
    def get_job(job_id: str) -> dict:
        return _call(client.get, job_id)

    @server.tool(name="list_jobs", description="List recent Dream jobs.")
    def list_jobs(limit: int = 50) -> dict:
        return _call(client.list, limit=limit)

    @server.tool(name="cancel_job", description="Cancel a queued or generating job.")
    def cancel_job(job_id: str) -> dict:
        return _call(client.cancel, job_id)

    @server.tool(
        name="answer_job",
        description=(
            "Answer the preference questions a waiting job asked. Pass one "
            "answer per question, in order. An empty list skips."
        ),
    )
    def answer_job(job_id: str, answers: list[str]) -> dict:
        return _call(client.answer, job_id, answers)

    @server.tool(
        name="save_image",
        description="Save a finished draft to the output folder; returns the file path.",
    )
    def save_image(job_id: str) -> dict:
        result = _call(client.save, job_id)
        if "error" in result:
            return result
        return {
            "job_id": job_id,
            "path": result.get("path", ""),
            "saved": result.get("saved", False),
        }

    @server.tool(
        name="change_image",
        description=(
            "Edit an earlier image's prompt with an instruction; the new job "
            "reuses its seed, size and mode. Experimental."
        ),
    )
    def change_image(job_id: str, instruction: str) -> dict:
        return _call(client.change, job_id, instruction)

    @server.tool(name="upscale_image", description=UPSCALE_DESCRIPTION)
    def upscale_image(job_id: str, factor: int = 2) -> dict:
        return _call(client.upscale, job_id, factor)

    @server.tool(name="generate_from_reference", description=REFERENCE_DESCRIPTION)
    def generate_from_reference(prompt: str, reference_paths: list[str]) -> dict:
        if not prompt:
            return {"error": "provide a prompt for the edit"}
        if not reference_paths:
            return {"error": "provide at least one reference image path"}
        return _call(client.reference, prompt=prompt, reference_paths=reference_paths)

    @server.tool(name="generate_3d_model", description=MODEL3D_DESCRIPTION)
    def generate_3d_model(image_path: str = "", from_job: str = "",
                          description: str = "", texture: bool = True,
                          polygons: int = 0) -> dict:
        given = [bool(image_path), bool(from_job), bool(description)]
        if not any(given):
            return {"error": "provide an image_path, a from_job or a description"}
        if sum(given) > 1:
            return {"error": "provide exactly one input: image_path, from_job or description"}
        return _call(client.model3d, image_path=image_path, from_job=from_job,
                     description=description, texture=texture,
                     polygons=polygons)

    return server


def main() -> int:
    url, bearer = _api_config(None)
    client = ApiClient(url, bearer)
    server = create_server(client)
    server.run(transport="stdio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())