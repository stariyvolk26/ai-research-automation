import json

from .schemas import AnalyzeRequest


def paper_data(request: AnalyzeRequest) -> str:
    return json.dumps(
        {"research_question": request.research_question, "abstract": request.abstract},
        ensure_ascii=False,
    )


def input_block(data: str) -> str:
    # Экранируем скобки в данных, чтобы они не смешивались с разделителями.
    data = data.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    return f"<paper_input>\n{data}\n</paper_input>"


def paper_input(request: AnalyzeRequest) -> str:
    return input_block(paper_data(request))
