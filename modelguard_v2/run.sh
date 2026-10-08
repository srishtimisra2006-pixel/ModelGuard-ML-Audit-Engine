#!/usr/bin/env bash
source .venv/bin/activate
uvicorn backend.api.main:app --reload
