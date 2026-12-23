#! /bin/bash

# torch in .venv (pyproject.toml) is used for the build, so libtorch is not downloaded.
uv sync
