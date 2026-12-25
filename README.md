# Dream

Local image generation with MFlux on macOS. (Full documentation is written in
the final step; this placeholder exists so the package builds.)

Dream makes images one at a time, freeing the memory of the chat LLM (served by
oMLX) before each image and restoring exactly the models that were loaded
before. It exposes an HTTP API, a command line and an MCP server.

See `docs/PLAN.md` for the build plan and `docs/OMLX-NOTES.md` for oMLX
findings.