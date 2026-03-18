from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

from openai import OpenAI


@dataclass(frozen=True)
class DeepSeekSettings:
    api_key: str
    base_url: str
    model: str

    @staticmethod
    def from_env() -> "DeepSeekSettings":
        api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        base_url = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip()
        model = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat").strip()
        return DeepSeekSettings(api_key=api_key, base_url=base_url, model=model)


class DeepSeekClient:
    def __init__(self, settings: DeepSeekSettings):
        if not settings.api_key:
            raise ValueError("DEEPSEEK_API_KEY is required")
        self._settings = settings
        self._client = OpenAI(api_key=settings.api_key, base_url=settings.base_url)

    def analyze_statement_json(self, statement: str) -> str:
        system = (
            "You are an assistant for competitive programming data generation. "
            "Extract constraints and key input format details. "
            "Return ONLY valid JSON object."
        )
        user = (
            "Given the following problem statement, extract a machine-readable JSON with keys: "
            "input_format, output_format, variables (array of {name, type, range, notes}), "
            "naming (recommended variable names), edge_cases (array), and assumptions (array). "
            "If the statement has tiered subtasks / partial score constraints (e.g., 'for 20% of data ...', 'for 40% ...'), "
            "also extract a subtasks array with objects {percent, constraints_text}.\n\n"
            f"STATEMENT:\n{statement}"
        )
        resp = self._client.chat.completions.create(
            model=self._settings.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            response_format={"type": "json_object"},
            stream=False,
        )
        return resp.choices[0].message.content or "{}"

    def generate_gen_and_std(
        self,
        statement: str,
        analysis_json: str,
        cases: int,
        *,
        solution_hint: str | None = None,
        data_expectation: Literal["uniform", "extreme", "random", "custom"] | None = None,
        data_expectation_custom: str | None = None,
        spj: bool = False,
    ) -> tuple[str, str, str | None]:
        system = (
            "You write correct, deterministic Python code for competitive programming. "
            "Output must be valid JSON with keys gen_py and std_py (and checker_cc if requested). "
            "Do not include markdown."
        )

        expectation_hint = ""
        if data_expectation == "uniform":
            expectation_hint = (
                "Data expectation: uniform coverage. Distribute values across their allowed ranges as evenly as possible; "
                "avoid over-concentrating around a few values. Include both typical and boundary cases."
            )
        elif data_expectation == "extreme":
            expectation_hint = (
            "Data expectation: extreme-first for problem scale parameters. "
            "Identify the two key structural parameters in the input: "
            "(1) the number of test cases (e.g., T, Q, or similar), and "
            "(2) the size of each instance (e.g., N, M, K, number of items/elements per case). "
            "For these two parameters, at least 70% of generated values must be at their allowed minimum or maximum, "
            "with approximate balance between min and max across the dataset. "
            "The remaining ～30% should be sampled uniformly from the full valid range. "
            "For all other numeric fields (e.g., weights, values, times, costs, etc.), "
            "also apply extreme-first: ≥70% of values at global min/max (balanced), rest ～30% uniform over range. "
            "Strongly prioritize boundary conditions, zero-edge cases (e.g., decay=0, time=1), "
            "and adversarial configurations that expose incorrect greedy, sorting, or DP assumptions."
        )
        elif data_expectation == "random":
            expectation_hint = (
                "Data expectation: random coverage. Keep strong randomness while ensuring a reasonable spread; include some edge cases."
            )
        elif data_expectation == "custom":
            txt = (data_expectation_custom or "").strip()
            if txt:
                expectation_hint = f"Data expectation (custom): {txt}"
            else:
                expectation_hint = "Data expectation (custom): follow the user's intent (no extra text provided)."

        hard_requirements = (
            "Hard requirements for gen.py:\n"
            "- Always strictly follow ALL constraints and input format described in STATEMENT and ANALYSIS_JSON.\n"
            "- If the statement/analysis contains tiered subtasks/partial score constraints like '20%/40%/60%/100%', "
            "then gen.py must generate testcases in groups that approximately match those percentages. "
            "Recommended deterministic split: let a=round(cases*0.2), b=round(cases*0.2), c=round(cases*0.2), remaining for 100%; "
            "map them to tiers in increasing order. If subtasks are cumulative (e.g. 40% includes 20%), still ensure the first group "
            "satisfies the smallest tier, then broaden constraints for later groups.\n"
            "- Your chosen data expectation mode (uniform/extreme/random/custom) must never violate any of the above constraints."
        )

        solution_hint_txt = (solution_hint or "").strip()
        solution_hint_block = (
            f"Optional solution hint from the user (may be incomplete):\n{solution_hint_txt}\n\n"
            "You may use this hint to improve std.py correctness and to design more targeted tests in gen.py, "
            "but you must NOT contradict STATEMENT/ANALYSIS_JSON.\n\n"
            if solution_hint_txt
            else ""
        )

        user = (
            "Write two Python scripts:\n"
            "1) gen.py: CLI args --seed, --cases, --outdir. It must generate exactly <cases> inputs. "
            "Write files 1.in..cases.in into outdir. Use random with the given seed. "
            "Make data cover edge cases and typical cases.\n"
            "2) std.py: Reads from stdin, writes to stdout. Must solve the problem correctly.\n"
            + ("3) checker.cc: ONLY if spj=true. Use testlib.h (C++17). Validate contestant output against std.py behavior. "
               "Follow the problem statement precisely; reject malformed outputs; provide clear messages.\n" if spj else "")
            + "\n"
            + f"cases={cases}\n\n"
            + f"{hard_requirements}\n\n"
            + solution_hint_block
            + (f"{expectation_hint}\n\n" if expectation_hint else "")
            + (f"spj={spj}\n\n" if spj else "")
            + f"STATEMENT:\n{statement}\n\n"
            + f"ANALYSIS_JSON:\n{analysis_json}\n"
            + 'Return ONLY JSON: {"gen_py": "...", "std_py": "..."' + (', "checker_cc": "..."' if spj else "") + "}"
        )
        resp = self._client.chat.completions.create(
            model=self._settings.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            response_format={"type": "json_object"},
            stream=False,
        )
        content = resp.choices[0].message.content or "{}"
        import json

        obj = json.loads(content)
        gen_py = obj.get("gen_py", "")
        std_py = obj.get("std_py", "")
        checker_cc = obj.get("checker_cc")
        if not gen_py or not std_py:
            raise ValueError("DeepSeek did not return gen_py/std_py")
        if spj and not checker_cc:
            raise ValueError("DeepSeek did not return checker_cc for SPJ")
        return gen_py, std_py, checker_cc

    def repair_gen_and_std(
        self,
        statement: str,
        analysis_json: str,
        cases: int,
        *,
        prev_gen_py: str,
        prev_std_py: str,
        error_log: str,
        solution_hint: str | None = None,
        data_expectation: Literal["uniform", "extreme", "random", "custom"] | None = None,
        data_expectation_custom: str | None = None,
        spj: bool = False,
    ) -> tuple[str, str, str | None]:
        system = (
            "You repair Python code for competitive programming data generation. "
            "Output must be valid JSON with keys gen_py and std_py (and checker_cc if requested). "
            "Do not include markdown."
        )

        expectation_hint = ""
        if data_expectation == "uniform":
            expectation_hint = (
                "Data expectation: uniform coverage. Distribute values across their allowed ranges as evenly as possible; "
                "avoid over-concentrating around a few values. Include both typical and boundary cases."
            )
        elif data_expectation == "extreme":
            expectation_hint = (
                "Data expectation: extreme-first. At least 70% of generated numeric values must be at the allowed minimum or "
                "maximum (balanced across min/max); the remaining ~30% should be spread evenly across the range. Prioritize "
                "boundary values, corner cases, adversarial patterns, and cases that commonly break wrong solutions."
            )
        elif data_expectation == "random":
            expectation_hint = (
                "Data expectation: random coverage. Keep strong randomness while ensuring a reasonable spread; include some edge cases."
            )
        elif data_expectation == "custom":
            txt = (data_expectation_custom or "").strip()
            if txt:
                expectation_hint = f"Data expectation (custom): {txt}"
            else:
                expectation_hint = "Data expectation (custom): follow the user's intent (no extra text provided)."

        solution_hint_txt = (solution_hint or "").strip()
        solution_hint_block = (
            f"Optional solution hint from the user (may be incomplete):\n{solution_hint_txt}\n\n"
            "You may use this hint, but you must NOT contradict STATEMENT/ANALYSIS_JSON.\n\n"
            if solution_hint_txt
            else ""
        )

        user = (
            "You are given a failing gen.py and std.py along with runtime logs. "
            "Fix the code so that:\n"
            "- gen.py always generates valid inputs strictly following STATEMENT and ANALYSIS_JSON constraints\n"
            "- std.py always solves the problem correctly\n"
            "- gen.py CLI supports both flag args (--seed --cases --outdir) and positional fallback (seed cases outdir)\n"
            + ("- Because spj=true, also provide checker.cc using testlib.h (C++17) that validates contestant outputs consistently with std.py\n" if spj else "")
            + "Return only JSON with keys gen_py and std_py" + (" and checker_cc" if spj else "") + ".\n\n"
            + f"cases={cases}\n\n"
            + solution_hint_block
            + (f"{expectation_hint}\n\n" if expectation_hint else "")
            + (f"spj={spj}\n\n" if spj else "")
            + f"STATEMENT:\n{statement}\n\n"
            + f"ANALYSIS_JSON:\n{analysis_json}\n\n"
            + "PREVIOUS gen.py:\n" + prev_gen_py + "\n\n"
            + "PREVIOUS std.py:\n" + prev_std_py + "\n\n"
            + "ERROR LOG:\n" + error_log + "\n"
        )

        resp = self._client.chat.completions.create(
            model=self._settings.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            response_format={"type": "json_object"},
            stream=False,
        )
        content = resp.choices[0].message.content or "{}"
        import json

        obj = json.loads(content)
        gen_py = obj.get("gen_py", "")
        std_py = obj.get("std_py", "")
        checker_cc = obj.get("checker_cc")
        if not gen_py or not std_py:
            raise ValueError("DeepSeek did not return repaired gen_py/std_py")
        if spj and not checker_cc:
            raise ValueError("DeepSeek did not return checker_cc for SPJ")
        return gen_py, std_py, checker_cc

    def generate_std_cpp(
        self,
        statement: str,
        analysis_json: str,
        *,
        solution_hint: str | None = None,
    ) -> str:
        system = (
            "You write correct and efficient C++17 code for competitive programming. "
            "Output must be valid JSON with key std_cpp. "
            "Do not include markdown."
        )

        solution_hint_txt = (solution_hint or "").strip()
        solution_hint_block = (
            f"Optional solution hint from the user (may be incomplete):\n{solution_hint_txt}\n\n"
            "You may use this hint, but you must NOT contradict STATEMENT/ANALYSIS_JSON.\n\n"
            if solution_hint_txt
            else ""
        )

        user = (
            "Write one C++17 program std.cpp that reads from stdin and writes to stdout. "
            "It must solve the problem correctly and efficiently (avoid TLE). "
            "Return ONLY JSON: {\"std_cpp\": \"...\"}.\n\n"
            + solution_hint_block
            + f"STATEMENT:\n{statement}\n\n"
            + f"ANALYSIS_JSON:\n{analysis_json}\n"
        )

        resp = self._client.chat.completions.create(
            model=self._settings.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            response_format={"type": "json_object"},
            stream=False,
        )
        content = resp.choices[0].message.content or "{}"
        import json

        obj = json.loads(content)
        std_cpp = obj.get("std_cpp", "")
        if not std_cpp:
            raise ValueError("DeepSeek did not return std_cpp")
        return std_cpp

    def repair_std_cpp(
        self,
        statement: str,
        analysis_json: str,
        *,
        prev_std_cpp: str,
        error_log: str,
        solution_hint: str | None = None,
    ) -> str:
        system = (
            "You repair C++17 code for competitive programming. "
            "Output must be valid JSON with key std_cpp. "
            "Do not include markdown."
        )

        solution_hint_txt = (solution_hint or "").strip()
        solution_hint_block = (
            f"Optional solution hint from the user (may be incomplete):\n{solution_hint_txt}\n\n"
            "You may use this hint, but you must NOT contradict STATEMENT/ANALYSIS_JSON.\n\n"
            if solution_hint_txt
            else ""
        )

        user = (
            "You are given a failing/slow std.cpp along with runtime logs. "
            "Fix std.cpp so that it solves correctly and efficiently. "
            "Return ONLY JSON: {\"std_cpp\": \"...\"}.\n\n"
            + solution_hint_block
            + f"STATEMENT:\n{statement}\n\n"
            + f"ANALYSIS_JSON:\n{analysis_json}\n\n"
            + "PREVIOUS std.cpp:\n" + prev_std_cpp + "\n\n"
            + "ERROR LOG:\n" + error_log + "\n"
        )

        resp = self._client.chat.completions.create(
            model=self._settings.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            response_format={"type": "json_object"},
            stream=False,
        )
        content = resp.choices[0].message.content or "{}"
        import json

        obj = json.loads(content)
        std_cpp = obj.get("std_cpp", "")
        if not std_cpp:
            raise ValueError("DeepSeek did not return repaired std_cpp")
        return std_cpp

    def generate_gen_only(
        self,
        statement: str,
        analysis_json: str,
        cases: int,
        *,
        solution_hint: str | None = None,
        data_expectation: Literal["uniform", "extreme", "random", "custom"] | None = None,
        data_expectation_custom: str | None = None,
        spj: bool = False,
    ) -> tuple[str, str | None]:
        system = (
            "You write correct, deterministic Python code for competitive programming data generation. "
            "Output must be valid JSON with key gen_py (and checker_cc if requested). "
            "Do not include markdown."
        )

        expectation_hint = ""
        if data_expectation == "uniform":
            expectation_hint = (
                "Data expectation: uniform coverage. Distribute values across their allowed ranges as evenly as possible; "
                "avoid over-concentrating around a few values. Include both typical and boundary cases."
            )
        elif data_expectation == "extreme":
            expectation_hint = (
                "Data expectation: extreme-first. At least 70% of generated numeric values must be at the allowed minimum or "
                "maximum (balanced across min/max); the remaining ~30% should be spread evenly across the range. Prioritize "
                "boundary values, corner cases, adversarial patterns, and cases that commonly break wrong solutions."
            )
        elif data_expectation == "random":
            expectation_hint = (
                "Data expectation: random coverage. Keep strong randomness while ensuring a reasonable spread; include some edge cases."
            )
        elif data_expectation == "custom":
            txt = (data_expectation_custom or "").strip()
            if txt:
                expectation_hint = f"Data expectation (custom): {txt}"
            else:
                expectation_hint = "Data expectation (custom): follow the user's intent (no extra text provided)."

        hard_requirements = (
            "Hard requirements for gen.py:\n"
            "- Always strictly follow ALL constraints and input format described in STATEMENT and ANALYSIS_JSON.\n"
            "- If the statement/analysis contains tiered subtasks/partial score constraints like '20%/40%/60%/100%', "
            "then gen.py must generate testcases in groups that approximately match those percentages. "
            "Recommended deterministic split: let a=round(cases*0.2), b=round(cases*0.2), c=round(cases*0.2), remaining for 100%; "
            "map them to tiers in increasing order. If subtasks are cumulative (e.g. 40% includes 20%), still ensure the first group "
            "satisfies the smallest tier, then broaden constraints for later groups.\n"
            "- Your chosen data expectation mode (uniform/extreme/random/custom) must never violate any of the above constraints."
        )

        solution_hint_txt = (solution_hint or "").strip()
        solution_hint_block = (
            f"Optional solution hint from the user (may be incomplete):\n{solution_hint_txt}\n\n"
            "You may use this hint to design more targeted tests in gen.py, but you must NOT contradict STATEMENT/ANALYSIS_JSON.\n\n"
            if solution_hint_txt
            else ""
        )

        user = (
            "Write one Python script:\n"
            "gen.py: CLI args --seed, --cases, --outdir. It must generate exactly <cases> inputs. "
            "Write files 1.in..cases.in into outdir. Use random with the given seed. "
            "Make data cover edge cases and typical cases.\n"
            + ("Additionally, because spj=true, provide checker.cc using testlib.h (C++17) that validates contestant outputs; ensure it matches STATEMENT and ANALYSIS_JSON.\n" if spj else "")
            + "\n"
            + f"cases={cases}\n\n"
            + f"{hard_requirements}\n\n"
            + solution_hint_block
            + (f"{expectation_hint}\n\n" if expectation_hint else "")
            + (f"spj={spj}\n\n" if spj else "")
            + f"STATEMENT:\n{statement}\n\n"
            + f"ANALYSIS_JSON:\n{analysis_json}\n"
            + 'Return ONLY JSON: {"gen_py": "..."' + (', "checker_cc": "..."' if spj else "") + "}"
        )
        resp = self._client.chat.completions.create(
            model=self._settings.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            response_format={"type": "json_object"},
            stream=False,
        )
        content = resp.choices[0].message.content or "{}"
        import json

        obj = json.loads(content)
        gen_py = obj.get("gen_py", "")
        checker_cc = obj.get("checker_cc")
        if not gen_py:
            raise ValueError("DeepSeek did not return gen_py")
        if spj and not checker_cc:
            raise ValueError("DeepSeek did not return checker_cc for SPJ")
        return gen_py, checker_cc

    def repair_gen_only(
        self,
        statement: str,
        analysis_json: str,
        cases: int,
        *,
        prev_gen_py: str,
        error_log: str,
        solution_hint: str | None = None,
        data_expectation: Literal["uniform", "extreme", "random", "custom"] | None = None,
        data_expectation_custom: str | None = None,
        spj: bool = False,
    ) -> tuple[str, str | None]:
        system = (
            "You repair Python code for competitive programming data generation. "
            "Output must be valid JSON with key gen_py (and checker_cc if requested). "
            "Do not include markdown."
        )

        expectation_hint = ""
        if data_expectation == "uniform":
            expectation_hint = (
                "Data expectation: uniform coverage. Distribute values across their allowed ranges as evenly as possible; "
                "avoid over-concentrating around a few values. Include both typical and boundary cases."
            )
        elif data_expectation == "extreme":
            expectation_hint = (
                "Data expectation: extreme-first. At least 70% of generated numeric values must be at the allowed minimum or "
                "maximum (balanced across min/max); the remaining ~30% should be spread evenly across the range. Prioritize "
                "boundary values, corner cases, adversarial patterns, and cases that commonly break wrong solutions."
            )
        elif data_expectation == "random":
            expectation_hint = (
                "Data expectation: random coverage. Keep strong randomness while ensuring a reasonable spread; include some edge cases."
            )
        elif data_expectation == "custom":
            txt = (data_expectation_custom or "").strip()
            if txt:
                expectation_hint = f"Data expectation (custom): {txt}"
            else:
                expectation_hint = "Data expectation (custom): follow the user's intent (no extra text provided)."

        solution_hint_txt = (solution_hint or "").strip()
        solution_hint_block = (
            f"Optional solution hint from the user (may be incomplete):\n{solution_hint_txt}\n\n"
            "You may use this hint, but you must NOT contradict STATEMENT/ANALYSIS_JSON.\n\n"
            if solution_hint_txt
            else ""
        )

        user = (
            "You are given a failing gen.py along with runtime logs. "
            "Fix gen.py so that it always generates valid inputs strictly following STATEMENT and ANALYSIS_JSON constraints. "
            "gen.py CLI must support both flag args (--seed --cases --outdir) and positional fallback (seed cases outdir). "
            + ("Because spj=true, also provide checker.cc using testlib.h (C++17) matching the statement.\n" if spj else "")
            + 'Return ONLY JSON: {"gen_py": "..."' + (', "checker_cc": "..."' if spj else "") + "}.\n\n"
            + f"cases={cases}\n\n"
            + solution_hint_block
            + (f"{expectation_hint}\n\n" if expectation_hint else "")
            + (f"spj={spj}\n\n" if spj else "")
            + f"STATEMENT:\n{statement}\n\n"
            + f"ANALYSIS_JSON:\n{analysis_json}\n\n"
            + "PREVIOUS gen.py:\n" + prev_gen_py + "\n\n"
            + "ERROR LOG:\n" + error_log + "\n"
        )

        resp = self._client.chat.completions.create(
            model=self._settings.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            response_format={"type": "json_object"},
            stream=False,
        )
        content = resp.choices[0].message.content or "{}"
        import json

        obj = json.loads(content)
        gen_py = obj.get("gen_py", "")
        checker_cc = obj.get("checker_cc")
        if not gen_py:
            raise ValueError("DeepSeek did not return repaired gen_py")
        if spj and not checker_cc:
            raise ValueError("DeepSeek did not return checker_cc for SPJ")
        return gen_py, checker_cc
