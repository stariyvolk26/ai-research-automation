import argparse
import csv
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import httpx


def load_requests(dataset: Path) -> list[bytes]:
    data = json.loads(dataset.read_text(encoding="utf-8-sig"))
    wrapped = isinstance(data, dict)
    examples = data.get("cases") if wrapped else data
    if not isinstance(examples, list) or not examples:
        raise ValueError("Ожидается непустой список запросов или объект со списком cases.")

    requests: list[bytes] = []
    for number, example in enumerate(examples, start=1):
        request = example.get("request") if wrapped and isinstance(example, dict) else example
        if not isinstance(request, dict):
            raise ValueError(f"Пример {number} должен содержать объект запроса.")
        try:
            requests.append(json.dumps(request, ensure_ascii=False, allow_nan=False).encode("utf-8"))
        except ValueError as exc:
            raise ValueError(f"В примере {number} некорректный JSON запроса ({exc}).") from exc
    return requests


def request_result(client: httpx.Client, url: str, request: bytes) -> dict[str, object]:
    try:
        response = client.post(url, content=request, headers={"Content-Type": "application/json"})
    except httpx.RequestError as exc:
        return {"status_code": None, "error": type(exc).__name__, "message": str(exc)}

    try:
        body = response.json()
    except ValueError:
        body = response.text
    return {"status_code": response.status_code, "body": body}


def run_evaluation(dataset: Path, output: Path, url: str, client: httpx.Client) -> int:
    if dataset.resolve() == output.resolve():
        raise ValueError("Выберите отдельный путь для сводной таблицы.")
    requests = load_requests(dataset)
    output.parent.mkdir(parents=True, exist_ok=True)
    report = NamedTemporaryFile(
        mode="w", encoding="utf-8-sig", newline="", dir=output.parent, delete=False
    )
    temporary_path = Path(report.name)
    try:
        with report:
            writer = csv.writer(report, lineterminator="\n")
            writer.writerow(("запрос", "результат"))
            for request in requests:
                result = request_result(client, url, request)
                writer.writerow((request.decode("utf-8"), json.dumps(result, ensure_ascii=False)))
        temporary_path.replace(output)
    finally:
        temporary_path.unlink(missing_ok=True)
    return len(requests)


def main() -> None:
    parser = argparse.ArgumentParser(description="Собрать ответы API на запросы из проверочного набора.")
    parser.add_argument("--dataset", required=True, type=Path, help="Путь к набору в формате JSON")
    parser.add_argument("--output", required=True, type=Path, help="Путь к сводной таблице CSV")
    parser.add_argument("--url", default="http://127.0.0.1:8000/papers/analyze", help="Адрес метода API")
    parser.add_argument("--timeout", type=float, default=130, help="Время ожидания ответа в секундах")
    options = parser.parse_args()
    if not math.isfinite(options.timeout) or options.timeout <= 0:
        parser.error("Время ожидания должно быть положительным числом.")
    try:
        url = httpx.URL(options.url)
        if url.scheme not in {"http", "https"} or not url.host:
            raise ValueError("Укажите полный HTTP-адрес метода API.")
        with httpx.Client(timeout=options.timeout, trust_env=False) as client:
            count = run_evaluation(options.dataset, options.output, options.url, client)
    except (OSError, ValueError, httpx.InvalidURL) as exc:
        parser.error(str(exc))
    print(f"Таблица сохранена в {options.output}. Количество запросов — {count}.")


if __name__ == "__main__":
    main()
