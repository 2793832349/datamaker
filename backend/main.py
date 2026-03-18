from __future__ import annotations

import json
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
import time
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from .app_state import AppState
from .services.deepseek import DeepSeekClient, DeepSeekSettings
from .services.jobs import JobStore


load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")


def _persist_submission(
    *,
    job_id: str,
    statement: str,
    meta: dict,
    std_cpp: bytes | None,
) -> Path:
    base_dir = Path(__file__).resolve().parent / "_submissions"
    now = datetime.now(timezone.utc)
    target_dir = base_dir / now.strftime("%Y-%m-%d") / job_id
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "statement.txt").write_text(statement, encoding="utf-8")
    (target_dir / "meta.json").write_text(
        json.dumps(
            {"created_at": now.isoformat(), **meta},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    if std_cpp is not None:
        (target_dir / "std.cpp").write_bytes(std_cpp)
    return target_dir


class AnalyzeRequest(BaseModel):
    statement: str = Field(min_length=1)


class CreateJobRequest(BaseModel):
    statement: str = Field(min_length=1)
    cases: int = Field(default=20, ge=1, le=100)
    seed: int = Field(default=1, ge=0, le=2_000_000_000)
    data_prefix: str | None = None
    solution_hint: str | None = None
    data_expectation: Literal["uniform", "extreme", "random", "custom"] | None = None
    data_expectation_custom: str | None = None
    spj: bool = False


def create_app() -> FastAPI:
    settings = DeepSeekSettings.from_env()
    jobs = JobStore(root_dir=str(Path(__file__).resolve().parent / "_jobs"))
    state = AppState(settings=settings, jobs=jobs)

    app = FastAPI(title="datamaker-backend")

    web_root = Path(__file__).resolve().parent.parent
    index_html_path = web_root / "index.html"

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/", include_in_schema=False)
    def root_page():
        if not index_html_path.exists():
            raise HTTPException(status_code=404, detail="index.html not found")
        return HTMLResponse(index_html_path.read_text(encoding="utf-8"))

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon():
        return Response(status_code=204)

    @app.get("/api/health")
    def health():
        return {"ok": True}

    @app.post("/api/analyze")
    def analyze(req: AnalyzeRequest):
        try:
            client = DeepSeekClient(state.settings)
            content = client.analyze_statement_json(req.statement)
            try:
                obj = json.loads(content)
            except Exception:
                obj = {"raw": content}
            return {"analysis": obj}
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/jobs")
    def create_job(req: CreateJobRequest):
        job_id = state.jobs.create()
        data_prefix = (req.data_prefix or "").strip() or "data"
        if not re.fullmatch(r"[A-Za-z0-9._-]+", data_prefix):
            raise HTTPException(status_code=400, detail="Invalid data_prefix")
        solution_hint = (req.solution_hint or "").strip() or None

        data_expectation = req.data_expectation
        data_expectation_custom = (req.data_expectation_custom or "").strip() or None
        if data_expectation != "custom":
            data_expectation_custom = None

        extra = {"cases": req.cases, "seed": req.seed, "data_prefix": data_prefix, "spj": req.spj}
        if solution_hint:
            extra["solution_hint"] = solution_hint
        if data_expectation:
            extra["data_expectation"] = data_expectation
        if data_expectation_custom:
            extra["data_expectation_custom"] = data_expectation_custom
        state.jobs.set_state(job_id, "queued", extra)

        try:
            saved_dir = _persist_submission(
                job_id=job_id,
                statement=req.statement,
                meta={
                    "job_id": job_id,
                    "cases": req.cases,
                    "seed": req.seed,
                    "data_prefix": data_prefix,
                    "solution_hint": solution_hint,
                    "data_expectation": data_expectation,
                    "data_expectation_custom": data_expectation_custom,
                    "spj": req.spj,
                },
                std_cpp=None,
            )
            state.jobs._append_log(state.jobs.dir(job_id), f"[save] submission saved: {saved_dir}")
        except Exception as e:
            state.jobs._append_log(state.jobs.dir(job_id), f"[save] submission save failed: {e}")

        def worker() -> None:
            try:
                state.jobs.set_state(job_id, "running", {"step": "analyze"})
                client = DeepSeekClient(state.settings)
                analysis_json = client.analyze_statement_json(req.statement)
                state.jobs._append_log(state.jobs.dir(job_id), "[ai] analysis ready")

                state.jobs.set_state(job_id, "running", {"step": "codegen"})
                gen_py, std_py, checker_cc = client.generate_gen_and_std(
                    req.statement,
                    analysis_json,
                    req.cases,
                    solution_hint=solution_hint,
                    data_expectation=data_expectation,
                    data_expectation_custom=data_expectation_custom,
                    spj=req.spj,
                )
                state.jobs._append_log(state.jobs.dir(job_id), "[ai] gen.py/std.py ready")

                max_repairs = 2
                cpp_fallback_used = False
                for attempt in range(max_repairs + 1):
                    try:
                        state.jobs.run_generation(
                            job_id,
                            gen_py=gen_py,
                            std_py=std_py,
                            cases=req.cases,
                            seed=req.seed,
                            data_prefix=data_prefix,
                            checker_cc=checker_cc.encode("utf-8") if isinstance(checker_cc, str) else checker_cc,
                            spj=req.spj,
                        )
                        break
                    except Exception as e:
                        msg = str(e)
                        job_dir = state.jobs.dir(job_id)
                        state.jobs._append_log(job_dir, f"[auto-fix] generation failed: {msg}")
                        if attempt >= max_repairs:
                            raise

                        is_std_timeout = ("std_failed" in msg) and ("timed out" in msg)
                        if is_std_timeout and not cpp_fallback_used:
                            cpp_fallback_used = True
                            err_log = state.jobs.read_log(job_id, tail=20000)
                            state.jobs.set_state(job_id, "running", {"step": "std_cpp_codegen"})
                            state.jobs._append_log(job_dir, "[auto-fix] std.py timeout detected, switching to std.cpp ...")
                            std_cpp_text = client.generate_std_cpp(
                                req.statement,
                                analysis_json,
                                solution_hint=solution_hint,
                            )
                            std_cpp = std_cpp_text.encode("utf-8")

                            try:
                                state.jobs.run_generation_with_cpp_std(
                                    job_id,
                                    gen_py=gen_py,
                                    std_cpp=std_cpp,
                                    cases=req.cases,
                                    seed=req.seed,
                                    data_prefix=data_prefix,
                                    checker_cc=checker_cc.encode("utf-8") if isinstance(checker_cc, str) else checker_cc,
                                    spj=req.spj,
                                )
                                break
                            except Exception as e2:
                                msg2 = str(e2)
                                state.jobs._append_log(job_dir, f"[auto-fix] std.cpp run failed: {msg2}")
                                err_log2 = state.jobs.read_log(job_id, tail=20000)
                                state.jobs.set_state(job_id, "running", {"step": "std_cpp_repair"})
                                state.jobs._append_log(job_dir, "[auto-fix] repairing std.cpp with DeepSeek (1/1) ...")
                                std_cpp_text = client.repair_std_cpp(
                                    req.statement,
                                    analysis_json,
                                    prev_std_cpp=std_cpp_text,
                                    error_log=err_log2,
                                    solution_hint=solution_hint,
                                )
                                std_cpp = std_cpp_text.encode("utf-8")
                                state.jobs.run_generation_with_cpp_std(
                                    job_id,
                                    gen_py=gen_py,
                                    std_cpp=std_cpp,
                                    cases=req.cases,
                                    seed=req.seed,
                                    data_prefix=data_prefix,
                                    checker_cc=checker_cc.encode("utf-8") if isinstance(checker_cc, str) else checker_cc,
                                    spj=req.spj,
                                )
                                break

                        if not ("gen_failed:" in msg or "std_failed" in msg):
                            raise
                        err_log = state.jobs.read_log(job_id, tail=20000)
                        state.jobs.set_state(job_id, "running", {"step": f"repair_{attempt + 1}"})
                        state.jobs._append_log(job_dir, f"[auto-fix] repairing with DeepSeek (attempt {attempt + 1}/{max_repairs}) ...")
                        gen_py, std_py, checker_cc = client.repair_gen_and_std(
                            req.statement,
                            analysis_json,
                            req.cases,
                            prev_gen_py=gen_py,
                            prev_std_py=std_py,
                            error_log=err_log,
                            solution_hint=solution_hint,
                            data_expectation=data_expectation,
                            data_expectation_custom=data_expectation_custom,
                            spj=req.spj,
                        )
                        state.jobs._append_log(job_dir, "[auto-fix] repaired gen.py/std.py ready, retrying ...")
                        time.sleep(0.2)
            except Exception as e:
                try:
                    state.jobs.set_state(job_id, "error", {"error": str(e)})
                    state.jobs._append_log(state.jobs.dir(job_id), f"ERROR: {e}")
                except Exception:
                    pass

        t = threading.Thread(target=worker, daemon=True)
        t.start()

        return {"job_id": job_id}

    @app.post("/api/jobs_with_std")
    async def create_job_with_std(
        statement: str = Form(...),
        cases: int = Form(20),
        seed: int = Form(1),
        data_prefix: str | None = Form(None),
        solution_hint: str | None = Form(None),
        data_expectation: Literal["uniform", "extreme", "random", "custom"] | None = Form(None),
        data_expectation_custom: str | None = Form(None),
        spj: bool = Form(False),
        std_cpp: UploadFile | None = File(None),
    ):
        job_id = state.jobs.create()
        data_prefix_norm = (data_prefix or "").strip() or "data"
        if not re.fullmatch(r"[A-Za-z0-9._-]+", data_prefix_norm):
            raise HTTPException(status_code=400, detail="Invalid data_prefix")
        solution_hint_norm = (solution_hint or "").strip() or None

        data_expectation_custom_norm = (data_expectation_custom or "").strip() or None
        if data_expectation != "custom":
            data_expectation_custom_norm = None

        extra = {"cases": cases, "seed": seed, "data_prefix": data_prefix_norm, "spj": spj}
        if std_cpp is not None and std_cpp.filename:
            extra["std"] = "cpp"
        if solution_hint_norm:
            extra["solution_hint"] = solution_hint_norm
        if data_expectation:
            extra["data_expectation"] = data_expectation
        if data_expectation_custom_norm:
            extra["data_expectation_custom"] = data_expectation_custom_norm
        state.jobs.set_state(job_id, "queued", extra)

        async def read_cpp() -> bytes:
            if std_cpp is None or not std_cpp.filename:
                return b""
            return await std_cpp.read()

        cpp_bytes = await read_cpp()

        try:
            saved_dir = _persist_submission(
                job_id=job_id,
                statement=statement,
                meta={
                    "job_id": job_id,
                    "cases": cases,
                    "seed": seed,
                    "data_prefix": data_prefix_norm,
                    "solution_hint": solution_hint_norm,
                    "data_expectation": data_expectation,
                    "data_expectation_custom": data_expectation_custom_norm,
                    "spj": spj,
                    "has_std_cpp": bool(cpp_bytes),
                },
                std_cpp=cpp_bytes if cpp_bytes else None,
            )
            state.jobs._append_log(state.jobs.dir(job_id), f"[save] submission saved: {saved_dir}")
        except Exception as e:
            state.jobs._append_log(state.jobs.dir(job_id), f"[save] submission save failed: {e}")

        def worker() -> None:
            try:
                client = DeepSeekClient(state.settings)

                state.jobs.set_state(job_id, "running", {"step": "analyze"})
                analysis_json = client.analyze_statement_json(statement)
                state.jobs._append_log(state.jobs.dir(job_id), "[ai] analysis ready")

                if cpp_bytes:
                    state.jobs.set_state(job_id, "running", {"step": "codegen"})
                    gen_py, checker_cc = client.generate_gen_only(
                        statement,
                        analysis_json,
                        cases,
                        solution_hint=solution_hint_norm,
                        data_expectation=data_expectation,
                        data_expectation_custom=data_expectation_custom_norm,
                        spj=spj,
                    )
                    state.jobs._append_log(state.jobs.dir(job_id), "[ai] gen.py ready")

                    max_repairs = 2
                    for attempt in range(max_repairs + 1):
                        try:
                            state.jobs.run_generation_with_cpp_std(
                                job_id,
                                gen_py=gen_py,
                                std_cpp=cpp_bytes,
                                cases=cases,
                                seed=seed,
                                data_prefix=data_prefix_norm,
                                checker_cc=checker_cc.encode("utf-8") if isinstance(checker_cc, str) else checker_cc,
                                spj=spj,
                            )
                            break
                        except Exception as e:
                            msg = str(e)
                            job_dir = state.jobs.dir(job_id)
                            state.jobs._append_log(job_dir, f"[auto-fix] generation failed: {msg}")
                            if attempt >= max_repairs:
                                raise
                            if "gen_failed:" not in msg:
                                raise
                            err_log = state.jobs.read_log(job_id, tail=20000)
                            state.jobs.set_state(job_id, "running", {"step": f"repair_{attempt + 1}"})
                            state.jobs._append_log(job_dir, f"[auto-fix] repairing gen.py with DeepSeek (attempt {attempt + 1}/{max_repairs}) ...")
                            gen_py = client.repair_gen_only(
                                statement,
                                analysis_json,
                                cases,
                                prev_gen_py=gen_py,
                                error_log=err_log,
                                solution_hint=solution_hint_norm,
                                data_expectation=data_expectation,
                                data_expectation_custom=data_expectation_custom_norm,
                                spj=spj,
                            )
                            # repair_gen_only may also return checker_cc when spj
                            if isinstance(gen_py, tuple):
                                gen_py, checker_cc = gen_py
                            state.jobs._append_log(job_dir, "[auto-fix] repaired gen.py ready, retrying ...")
                            time.sleep(0.2)
                else:
                    state.jobs.set_state(job_id, "running", {"step": "codegen"})
                    gen_py, std_py, checker_cc = client.generate_gen_and_std(
                        statement,
                        analysis_json,
                        cases,
                        solution_hint=solution_hint_norm,
                        data_expectation=data_expectation,
                        data_expectation_custom=data_expectation_custom_norm,
                        spj=spj,
                    )
                    state.jobs._append_log(state.jobs.dir(job_id), "[ai] gen.py/std.py ready")

                    max_repairs = 2
                    cpp_fallback_used = False
                    for attempt in range(max_repairs + 1):
                        try:
                            state.jobs.run_generation(
                                job_id,
                                gen_py=gen_py,
                                std_py=std_py,
                                cases=cases,
                                seed=seed,
                                data_prefix=data_prefix_norm,
                                checker_cc=checker_cc.encode("utf-8") if isinstance(checker_cc, str) else checker_cc,
                                spj=spj,
                            )
                            break
                        except Exception as e:
                            msg = str(e)
                            job_dir = state.jobs.dir(job_id)
                            state.jobs._append_log(job_dir, f"[auto-fix] generation failed: {msg}")
                            if attempt >= max_repairs:
                                raise

                            is_std_timeout = ("std_failed" in msg) and ("timed out" in msg)
                            if is_std_timeout and not cpp_fallback_used:
                                cpp_fallback_used = True
                                err_log = state.jobs.read_log(job_id, tail=20000)
                                state.jobs.set_state(job_id, "running", {"step": "std_cpp_codegen"})
                                state.jobs._append_log(job_dir, "[auto-fix] std.py timeout detected, switching to std.cpp ...")
                                std_cpp_text = client.generate_std_cpp(
                                    statement,
                                    analysis_json,
                                    solution_hint=solution_hint_norm,
                                )
                                std_cpp = std_cpp_text.encode("utf-8")

                                try:
                                    state.jobs.run_generation_with_cpp_std(
                                        job_id,
                                        gen_py=gen_py,
                                        std_cpp=std_cpp,
                                        cases=cases,
                                        seed=seed,
                                        data_prefix=data_prefix_norm,
                                        checker_cc=checker_cc.encode("utf-8") if isinstance(checker_cc, str) else checker_cc,
                                        spj=spj,
                                    )
                                    break
                                except Exception as e2:
                                    msg2 = str(e2)
                                    state.jobs._append_log(job_dir, f"[auto-fix] std.cpp run failed: {msg2}")
                                    err_log2 = state.jobs.read_log(job_id, tail=20000)
                                    state.jobs.set_state(job_id, "running", {"step": "std_cpp_repair"})
                                    state.jobs._append_log(job_dir, "[auto-fix] repairing std.cpp with DeepSeek (1/1) ...")
                                    std_cpp_text = client.repair_std_cpp(
                                        statement,
                                        analysis_json,
                                        prev_std_cpp=std_cpp_text,
                                        error_log=err_log2,
                                        solution_hint=solution_hint_norm,
                                    )
                                    std_cpp = std_cpp_text.encode("utf-8")
                                    state.jobs.run_generation_with_cpp_std(
                                        job_id,
                                        gen_py=gen_py,
                                        std_cpp=std_cpp,
                                        cases=cases,
                                        seed=seed,
                                        data_prefix=data_prefix_norm,
                                        checker_cc=checker_cc.encode("utf-8") if isinstance(checker_cc, str) else checker_cc,
                                        spj=spj,
                                    )
                                    break

                            if not ("gen_failed:" in msg or "std_failed" in msg):
                                raise
                            err_log = state.jobs.read_log(job_id, tail=20000)
                            state.jobs.set_state(job_id, "running", {"step": f"repair_{attempt + 1}"})
                            state.jobs._append_log(job_dir, f"[auto-fix] repairing with DeepSeek (attempt {attempt + 1}/{max_repairs}) ...")
                            gen_py, std_py, checker_cc = client.repair_gen_and_std(
                                statement,
                                analysis_json,
                                cases,
                                prev_gen_py=gen_py,
                                prev_std_py=std_py,
                                error_log=err_log,
                                solution_hint=solution_hint_norm,
                                data_expectation=data_expectation,
                                data_expectation_custom=data_expectation_custom_norm,
                                spj=spj,
                            )
                            state.jobs._append_log(job_dir, "[auto-fix] repaired gen.py/std.py ready, retrying ...")
                            time.sleep(0.2)
            except Exception as e:
                try:
                    state.jobs.set_state(job_id, "error", {"error": str(e)})
                    state.jobs._append_log(state.jobs.dir(job_id), f"ERROR: {e}")
                except Exception:
                    pass

        t = threading.Thread(target=worker, daemon=True)
        t.start()

        return {"job_id": job_id}

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str, tail: int = 4000):
        try:
            status = state.jobs.read_status(job_id)
            log = state.jobs.read_log(job_id, tail=tail)
            return {"status": status, "log": log}
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="job not found")

    @app.get("/api/jobs/{job_id}/download")
    def download(job_id: str):
        try:
            status = state.jobs.read_status(job_id)
            if status.get("state") != "done":
                raise HTTPException(status_code=409, detail="job not done")
            job_dir = state.jobs.dir(job_id)
            zip_path = job_dir / "dataset.zip"
            if not zip_path.exists():
                raise HTTPException(status_code=404, detail="zip not found")
            return FileResponse(str(zip_path), filename=f"dataset-{job_id}.zip")
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="job not found")

    @app.delete("/api/jobs/{job_id}")
    def delete_job(job_id: str):
        try:
            state.jobs.cleanup(job_id)
            return JSONResponse({"ok": True})
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="job not found")

    return app


app = create_app()
