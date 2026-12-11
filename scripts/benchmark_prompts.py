import argparse
import asyncio
import json
import platform
import sys
from datetime import datetime, timezone
from importlib.metadata import version as package_version
from pathlib import Path
from time import perf_counter

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.llm import Settings
from app.main import app
from app.prompts import paper_data, paper_input
from app.schemas import AnalyzeRequest


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save_run(output: Path, run: dict) -> None:
    temporary = output.with_name(f"{output.name}.tmp")
    temporary.write_text(json.dumps(run, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)


async def benchmark(dataset: Path, variants_file: Path, output: Path) -> None:
    cases = read_json(dataset)["cases"]
    variants = read_json(variants_file)["variants"]
    if not cases or not variants:
        raise ValueError("Нужны непустой набор и хотя бы один вариант промпта.")
    if len({item["id"] for item in variants}) != len(variants):
        raise ValueError("Идентификаторы вариантов должны быть уникальными.")
    render_input = {"json": paper_data, "paper_input": paper_input}
    if any(item["input"] not in render_input or not item["system"] for item in variants):
        raise ValueError("Каждому варианту нужны шаблон сообщения и формат входа.")

    settings = Settings(_env_file=None, base_url="http://127.0.0.1:11434/v1",
                        model="qwen3:4b-instruct-2507-q4_K_M", api_key=None,
                        seed=42, top_p=1.0, timeout_seconds=120)
    messages = []
    provider_result = None
    async with httpx.AsyncClient(base_url="http://127.0.0.1:11434/", timeout=120, trust_env=False) as ollama:
        version = (await ollama.get("api/version")).raise_for_status().json()["version"]
        models = (await ollama.get("api/tags")).raise_for_status().json()["models"]
        model = next(item for item in models if item["name"] == settings.model)

        async def forward(request: httpx.Request) -> httpx.Response:
            nonlocal provider_result
            payload = json.loads(request.content)
            payload["messages"] = messages
            response = await ollama.post("v1/chat/completions", json=payload)
            try:
                body = response.json()
            except ValueError:
                body = response.text
            provider_result = {"status_code": response.status_code, "body": body}
            return response

        async with httpx.AsyncClient(transport=httpx.MockTransport(forward),
                                     base_url=str(settings.base_url).rstrip("/") + "/") as provider:
            app.state.settings = settings
            app.state.llm_client = provider
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://app.test") as api:
                warmup = AnalyzeRequest(research_question="Помогает ли повторение запоминать формулы?",
                                        abstract="Через неделю студенты вспомнили больше формул после повторения.")
                messages = [{"role": "system", "content": variants[0]["system"]},
                            {"role": "user", "content": render_input[variants[0]["input"]](warmup)}]
                await api.post("/papers/analyze", json=warmup.model_dump())
                if provider_result is None or provider_result["status_code"] != 200:
                    raise RuntimeError("Запрос для прогрева модели завершился ошибкой.")
                running = (await ollama.get("api/ps")).raise_for_status().json()["models"]
                active = next(item for item in running if item["name"] == settings.model)
                run = {
                    "dataset": dataset.as_posix(),
                    "variants": variants,
                    "settings": {"python": platform.python_version(), "ollama_version": version,
                                 "opentelemetry_api": package_version("opentelemetry-api"),
                                 "model": settings.model, "model_digest": model["digest"],
                                 "context_length": active["context_length"], "vram_bytes": active["size_vram"],
                                 "temperature": 0, "seed": settings.seed, "top_p": settings.top_p,
                                 "max_tokens": 1024, "external_api_cost_rub": 0},
                    "observations": [],
                    "completed": False,
                }
                output.parent.mkdir(parents=True, exist_ok=True)
                save_run(output, run)
                for case_index, case in enumerate(cases):
                    offset = case_index % len(variants)
                    ordered = variants[offset:] + variants[:offset]
                    request = AnalyzeRequest.model_validate({**case["request"], "temperature": 0})
                    for variant in ordered:
                        messages = [{"role": "system", "content": variant["system"]},
                                    {"role": "user", "content": render_input[variant["input"]](request)}]
                        provider_result = None
                        started_at = datetime.now(timezone.utc).isoformat()
                        started = perf_counter()
                        reply = await api.post("/papers/analyze", json=request.model_dump())
                        seconds = round(perf_counter() - started, 6)
                        run["observations"].append({
                            "variant": variant["id"], "case_id": case["id"], "started_at": started_at,
                            "seconds": seconds, "http_status": reply.status_code, "body": reply.json(),
                            "provider": provider_result,
                        })
                        save_run(output, run)
                        print(f'{len(run["observations"])}/{len(cases) * len(variants)} '
                              f'{case["id"]} {variant["id"]} {reply.status_code} {seconds:.2f} s', flush=True)
                run["completed"] = True
                save_run(output, run)


def main() -> None:
    parser = argparse.ArgumentParser(description="Сравнить варианты промпта на локальной Ollama.")
    parser.add_argument("--dataset", type=Path, default=Path("examples/error-analysis.json"))
    parser.add_argument("--variants", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() in {args.dataset.resolve(), args.variants.resolve()}:
        parser.error("Для результатов укажите отдельный файл.")
    asyncio.run(benchmark(args.dataset, args.variants, args.output))


if __name__ == "__main__":
    main()
