@echo off
call .venv\Scripts\activate
uvicorn backend.api.main:app --reload
