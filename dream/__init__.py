"""Dream: local image generation with MFlux on macOS.

A small service that makes images one at a time, freeing the memory of the
chat LLM (served by oMLX) before each image and restoring exactly the models
that were loaded before. Exposes an HTTP API, a command line and an MCP server.
"""

__version__ = "0.1.0"