from __future__ import annotations

import html
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, FileResponse

from backend.core.audit_pipeline import dataframe_from_upload, dataset_profile, run_audit

BASE_DIR = Path(__file__).resolve().parents[2]
FRONTEND_DIR = BASE_DIR / 'frontend'
AUDITS: dict[str, dict] = {}

app = FastAPI(
    title='ModelGuard API',
    description='ML Model Risk Auditor API for dataset validation, data quality, model evaluation, leakage screening, fairness and reproducibility.',
    version='2.0.0',
    docs_url='/docs',
    redoc_url='/redoc',
    openapi_url='/openapi.json',
)
app.add_middleware(CORSMiddleware, allow_origins=['*'], allow_credentials=False, allow_methods=['*'], allow_headers=['*'])

@app.get('/health', tags=['System'])
def health():
    return {'status':'ok','service':'ModelGuard API','version':'2.0.0'}

@app.get('/', include_in_schema=False)
def root():
    return FileResponse(FRONTEND_DIR / 'index.html')

@app.post('/api/v1/profile', tags=['Audit'])
async def profile(file: UploadFile = File(...), target: Optional[str] = Form(None)):
    try:
        content = await file.read()
        df = dataframe_from_upload(content, file.filename or 'dataset.csv')
        return {'dataset_name': file.filename, 'profile': dataset_profile(df, target or ''), 'columns': [str(c) for c in df.columns]}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

@app.post('/api/v1/audits', tags=['Audit'])
async def create_audit(file: UploadFile = File(...), target: Optional[str] = Form(None), group: Optional[str] = Form(None)):
    try:
        content = await file.read()
        df = dataframe_from_upload(content, file.filename or 'dataset.csv')
        result = run_audit(df, target, group, file.filename or 'dataset.csv')
        AUDITS[result['audit_id']] = result
        if result.get('status') == 'failed':
            raise HTTPException(status_code=422, detail={'message':result.get('error'), 'validation':result.get('validation')})
        return result
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f'Audit failed safely: {exc}')

@app.get('/api/v1/audits/{audit_id}', tags=['Audit'])
def get_audit(audit_id: str):
    result=AUDITS.get(audit_id)
    if not result: raise HTTPException(status_code=404, detail='Audit not found.')
    return result

@app.get('/api/v1/audits/{audit_id}/report', response_class=HTMLResponse, tags=['Audit'])
def audit_report(audit_id: str):
    result=AUDITS.get(audit_id)
    if not result: raise HTTPException(status_code=404, detail='Audit not found.')
    esc=lambda x: html.escape(str(x))
    rows=''.join(f"<tr><td>{esc(f['category'])}</td><td>{esc(f['severity'])}</td><td>{esc(f['finding'])}</td><td>{esc(f['recommendation'])}</td></tr>" for f in result['findings'])
    return f'''<!doctype html><html><head><meta charset="utf-8"><title>ModelGuard Audit Report</title><style>body{{font-family:Inter,Arial,sans-serif;background:#0b0f17;color:#e9eef7;padding:40px}}.card{{background:#151a24;border:1px solid #2a3140;border-radius:14px;padding:22px;margin:16px 0}}table{{width:100%;border-collapse:collapse}}th,td{{padding:12px;border-bottom:1px solid #2a3140;text-align:left}}.score{{font-size:48px;font-weight:800}}.muted{{color:#9ca7b8}}</style></head><body><h1>ModelGuard Audit Report</h1><p class="muted">{esc(result['dataset_name'])} · Target: {esc(result['target'])}</p><div class="card"><div class="score">{result['overall_score']}/100</div><strong>{esc(result['overall_status'])}</strong></div><div class="card"><h2>Dataset Profile</h2><pre>{esc(result['profile'])}</pre></div><div class="card"><h2>Risk Findings</h2><table><thead><tr><th>Category</th><th>Severity</th><th>Finding</th><th>Recommendation</th></tr></thead><tbody>{rows}</tbody></table></div><div class="card"><h2>Reproducibility</h2><pre>{esc(result['reproducibility'])}</pre></div></body></html>'''
