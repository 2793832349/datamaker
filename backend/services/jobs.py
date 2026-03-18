from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import uuid
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class JobResult:
    job_id: str


class JobStore:
    def __init__(self, root_dir: str):
        self._root = Path(root_dir)
        self._root.mkdir(parents=True, exist_ok=True)

    def _std_timeout_sec(self, in_path: Path) -> int:
        try:
            with in_path.open("r", encoding="utf-8", errors="replace") as f:
                first = f.readline().strip()
            first_token = first.split()[0] if first else "0"
            n = int(first_token)
            if n >= 200_000:
                return 30
            if n >= 100_000:
                return 25
            if n >= 50_000:
                return 20
            if n >= 10_000:
                return 15
            return 10
        except Exception:
            return 10

    def _input_preview(self, in_path: Path, limit_bytes: int = 4096) -> str:
        try:
            with in_path.open("rb") as f:
                raw = f.read(limit_bytes)
            txt = raw.decode("utf-8", errors="replace")
            if in_path.stat().st_size > limit_bytes:
                return txt + "\n... (truncated)"
            return txt
        except Exception as e:
            return f"(failed to read input preview: {e})"

    def create(self) -> str:
        job_id = uuid.uuid4().hex
        d = self._root / job_id
        d.mkdir(parents=True, exist_ok=False)
        (d / "status.json").write_text(json.dumps({"state": "created", "ts": time.time()}), encoding="utf-8")
        (d / "log.txt").write_text("", encoding="utf-8")
        return job_id

    def dir(self, job_id: str) -> Path:
        d = self._root / job_id
        if not d.exists():
            raise FileNotFoundError(job_id)
        return d

    def _append_log(self, job_dir: Path, msg: str) -> None:
        with (job_dir / "log.txt").open("a", encoding="utf-8") as f:
            f.write(msg.rstrip("\n") + "\n")

    def set_state(self, job_id: str, state: str, extra: dict[str, Any] | None = None) -> None:
        job_dir = self.dir(job_id)
        payload: dict[str, Any] = {"state": state, "ts": time.time()}
        if extra:
            payload.update(extra)
        (job_dir / "status.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    def read_status(self, job_id: str) -> dict[str, Any]:
        job_dir = self.dir(job_id)
        return json.loads((job_dir / "status.json").read_text(encoding="utf-8"))

    def read_log(self, job_id: str, tail: int = 4000) -> str:
        job_dir = self.dir(job_id)
        p = job_dir / "log.txt"
        if not p.exists():
            return ""
        txt = p.read_text(encoding="utf-8")
        if len(txt) <= tail:
            return txt
        return txt[-tail:]

    def run_generation(
        self,
        job_id: str,
        gen_py: str,
        std_py: str,
        cases: int,
        seed: int,
        data_prefix: str = "data",
        *,
        checker_cc: bytes | None = None,
        spj: bool = False,
    ) -> None:
        job_dir = self.dir(job_id)
        work = job_dir / "work"
        data = job_dir / "data"
        work.mkdir(parents=True, exist_ok=True)
        data.mkdir(parents=True, exist_ok=True)

        (work / "gen.py").write_text(gen_py, encoding="utf-8")
        (work / "std.py").write_text(std_py, encoding="utf-8")
        if checker_cc:
            (work / "checker.cc").write_bytes(checker_cc)

        self._append_log(job_dir, "[1/3] Running gen.py ...")
        self.set_state(job_id, "running", {"step": "gen"})

        try:
            try:
                self._run(
                    ["python3", str(work / "gen.py"), "--seed", str(seed), "--cases", str(cases), "--outdir", str(data)],
                    cwd=str(work),
                    timeout_sec=25,
                    job_dir=job_dir,
                )
            except Exception as e:
                self._append_log(job_dir, f"[gen] flag-args failed, fallback to positional args: {e}")
                self._run(
                    ["python3", str(work / "gen.py"), str(seed), str(cases), str(data)],
                    cwd=str(work),
                    timeout_sec=25,
                    job_dir=job_dir,
                )
        except Exception as e:
            raise RuntimeError(f"gen_failed: {e}") from e

        self._append_log(job_dir, "[2/3] Running std.py for outputs ...")
        self.set_state(job_id, "running", {"step": "std"})

        for i in range(1, cases + 1):
            in_path = data / f"{i}.in"
            out_path = data / f"{i}.out"
            if not in_path.exists():
                raise RuntimeError(f"Missing input file: {in_path.name}")
            with in_path.open("rb") as fin, out_path.open("wb") as fout:
                try:
                    self._run(
                        ["python3", str(work / "std.py")],
                        cwd=str(work),
                        timeout_sec=self._std_timeout_sec(in_path),
                        job_dir=job_dir,
                        stdin=fin,
                        stdout=fout,
                    )
                except Exception as e:
                    self._append_log(job_dir, f"[std] failing input preview case={i} (from {in_path.name}):")
                    self._append_log(job_dir, self._input_preview(in_path))
                    raise RuntimeError(f"std_failed case={i}: {e}") from e

        self._append_log(job_dir, "[3/3] Packaging zip ...")
        self.set_state(job_id, "running", {"step": "zip"})

        zip_path = job_dir / "dataset.zip"
        if zip_path.exists():
            zip_path.unlink()
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for i in range(1, cases + 1):
                in_path = data / f"{i}.in"
                out_path = data / f"{i}.out"
                if in_path.exists():
                    z.write(in_path, arcname=f"{data_prefix}{i}.in")
                if out_path.exists():
                    z.write(out_path, arcname=f"{data_prefix}{i}.out")
            # Attach artifacts for SPJ
            if checker_cc:
                z.write(work / "checker.cc", arcname="checker.cc")
            z.write(work / "gen.py", arcname="gen.py")
            z.write(work / "std.py", arcname="std.py")
            z.writestr(
                "README.txt",
                f"cases={cases}\nseed={seed}\ndata_prefix={data_prefix}\nspj={spj}\n"
                + ("checker=checker.cc\n" if checker_cc else ""),
            )

        self.set_state(
            job_id,
            "done",
            {"zip": "dataset.zip", "cases": cases, "seed": seed, "data_prefix": data_prefix, "spj": spj},
        )
        self._append_log(job_dir, "Done.")

    def run_generation_with_cpp_std(
        self,
        job_id: str,
        gen_py: str,
        std_cpp: bytes,
        cases: int,
        seed: int,
        data_prefix: str = "data",
        *,
        checker_cc: bytes | None = None,
        spj: bool = False,
    ) -> None:
        job_dir = self.dir(job_id)
        work = job_dir / "work"
        data = job_dir / "data"
        work.mkdir(parents=True, exist_ok=True)
        data.mkdir(parents=True, exist_ok=True)

        (work / "gen.py").write_text(gen_py, encoding="utf-8")
        (work / "std.cpp").write_bytes(std_cpp)
        if checker_cc:
            (work / "checker.cc").write_bytes(checker_cc)

        self._append_log(job_dir, "[0/4] Compiling std.cpp ...")
        self.set_state(job_id, "running", {"step": "compile"})

        std_bin = work / "std"
        if std_bin.exists():
            std_bin.unlink()
        self._run(
            [
                "g++",
                "-O2",
                "-std=c++17",
                "-pipe",
                "-static",
                "-s",
                str(work / "std.cpp"),
                "-o",
                str(std_bin),
            ],
            cwd=str(work),
            timeout_sec=45,
            job_dir=job_dir,
        )

        self._append_log(job_dir, "[1/4] Running gen.py ...")
        self.set_state(job_id, "running", {"step": "gen"})

        try:
            try:
                self._run(
                    ["python3", str(work / "gen.py"), "--seed", str(seed), "--cases", str(cases), "--outdir", str(data)],
                    cwd=str(work),
                    timeout_sec=25,
                    job_dir=job_dir,
                )
            except Exception as e:
                self._append_log(job_dir, f"[gen] flag-args failed, fallback to positional args: {e}")
                self._run(
                    ["python3", str(work / "gen.py"), str(seed), str(cases), str(data)],
                    cwd=str(work),
                    timeout_sec=25,
                    job_dir=job_dir,
                )
        except Exception as e:
            raise RuntimeError(f"gen_failed: {e}") from e

        self._append_log(job_dir, "[2/4] Running compiled std for outputs ...")
        self.set_state(job_id, "running", {"step": "std"})

        for i in range(1, cases + 1):
            in_path = data / f"{i}.in"
            out_path = data / f"{i}.out"
            if not in_path.exists():
                raise RuntimeError(f"Missing input file: {in_path.name}")
            with in_path.open("rb") as fin, out_path.open("wb") as fout:
                try:
                    self._run(
                        [str(std_bin)],
                        cwd=str(work),
                        timeout_sec=self._std_timeout_sec(in_path),
                        job_dir=job_dir,
                        stdin=fin,
                        stdout=fout,
                    )
                except Exception as e:
                    self._append_log(job_dir, f"[std] failing input preview case={i} (from {in_path.name}):")
                    self._append_log(job_dir, self._input_preview(in_path))
                    raise RuntimeError(f"std_failed case={i}: {e}") from e

        self._append_log(job_dir, "[3/4] Packaging zip ...")
        self.set_state(job_id, "running", {"step": "zip"})

        zip_path = job_dir / "dataset.zip"
        if zip_path.exists():
            zip_path.unlink()
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for i in range(1, cases + 1):
                in_path = data / f"{i}.in"
                out_path = data / f"{i}.out"
                if in_path.exists():
                    z.write(in_path, arcname=f"{data_prefix}{i}.in")
                if out_path.exists():
                    z.write(out_path, arcname=f"{data_prefix}{i}.out")
            z.write(work / "gen.py", arcname="gen.py")
            z.write(work / "std.cpp", arcname="std.cpp")
            if checker_cc:
                z.write(work / "checker.cc", arcname="checker.cc")
            z.writestr(
                "README.txt",
                f"cases={cases}\nseed={seed}\ndata_prefix={data_prefix}\nstd=cpp\nspj={spj}\n"
                + ("checker=checker.cc\n" if checker_cc else ""),
            )

        self.set_state(
            job_id,
            "done",
            {"zip": "dataset.zip", "cases": cases, "seed": seed, "std": "cpp", "data_prefix": data_prefix, "spj": spj},
        )
        self._append_log(job_dir, "Done.")

    def cleanup(self, job_id: str) -> None:
        job_dir = self.dir(job_id)
        shutil.rmtree(job_dir, ignore_errors=True)

    def _run(
        self,
        cmd: list[str],
        cwd: str,
        timeout_sec: int,
        job_dir: Path,
        stdin=None,
        stdout=None,
    ) -> None:
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        p = subprocess.run(
            cmd,
            cwd=cwd,
            env=env,
            stdin=stdin,
            stdout=stdout if stdout is not None else subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_sec,
        )
        if stdout is None and p.stdout:
            try:
                self._append_log(job_dir, p.stdout.decode("utf-8", errors="replace"))
            except Exception:
                self._append_log(job_dir, "(stdout decode error)")
        if p.stderr:
            self._append_log(job_dir, p.stderr.decode("utf-8", errors="replace"))
        if p.returncode != 0:
            raise RuntimeError(f"Command failed ({p.returncode}): {' '.join(cmd)}")
