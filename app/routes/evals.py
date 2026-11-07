"""Admin-only offline evaluation runs. Not on the production chat path."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from app.auth import require_admin
from app.evals.dataset import EvalCase, EvalDataset
from app.evals.runner import EvalRunner, get_run, store_run
from app.observability.logging import logger
from app.observability.request_context import get_request_id

router = APIRouter(prefix="/admin/evals", tags=["evals"], dependencies=[Depends(require_admin)])

_MAX_CASES = 100
_MAX_MODELS = 8


class EvalRunRequest(BaseModel):
    models: list[str] = Field(min_length=1, max_length=_MAX_MODELS)
    cases: list[EvalCase] = Field(min_length=1, max_length=_MAX_CASES)
    dataset_name: str = "inline"


@router.post("/runs")
async def create_eval_run(body: EvalRunRequest) -> dict:
    dataset = EvalDataset.from_cases(body.cases, name=body.dataset_name)
    run = await EvalRunner().run(dataset, body.models)
    store_run(run)
    logger.info(
        "eval_run_completed",
        extra={
            "request_id": get_request_id(),
            "status": "ok",
            "model": ",".join(run.models)[:200],
        },
    )
    return run.as_dict()


@router.get("/runs/{run_id}")
async def read_eval_run(run_id: str) -> dict:
    run = get_run(run_id)
    if run is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Eval run not found.")
    return run.as_dict()


@router.get("/runs/{run_id}/compare")
async def compare_eval_run(run_id: str) -> dict:
    run = get_run(run_id)
    if run is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Eval run not found.")
    return {"id": run.id, "models": run.models, "comparison": run.as_dict()["comparison"]}
