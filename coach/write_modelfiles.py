"""같은 GGUF 로 앱이 고르는 네 개 Ollama 태그의 Modelfile 을 만든다.

  python -m coach.write_modelfiles --gguf D:/models/jaso-coach.gguf --out ollama/generated
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# 태그는 앱의 coach style id 와 같다. 본문은 짧다.
# 채팅 요청이 build_system 을 보내면 그 문자열이 이 fallback 보다 우선해야 한다.
TAG_LINES: dict[str, str] = {
    "jaso-balance": "작성 관점은 균형이다. 사실은 고정하고, 해석은 면접에서 방어 가능하게 한다.",
    "jaso-evidence": "작성 관점은 사실과 수치다. 입력에 없는 숫자는 (미입력)으로 표시하고, 해석은 한 줄만 붙인다.",
    "jaso-insight": "작성 관점은 경험과 인사이트다. 입력에 없는 사실과 수치는 만들지 않는다.",
    "jaso-scan": "작성 관점은 독해와 개조다. 두괄식과 목록으로 정리하고 수식어를 줄인다.",
}


def render_modelfile(gguf: str, style_line: str) -> str:
    source = Path(gguf).as_posix()
    return (
        f"FROM {source}\n\n"
        "PARAMETER temperature 0.4\n"
        "PARAMETER num_ctx 8192\n"
        "PARAMETER repeat_penalty 1.05\n\n"
        "SYSTEM \"\"\"당신은 자소서 코치다. 제공된 경험에 없는 수치와 사실은 만들지 말고, "
        "없으면 질문하거나 (미입력)으로 표시한다. 한국어로 답한다.\n"
        f"{style_line}\"\"\"\n"
    )


def write_modelfiles(gguf: str, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for tag, line in TAG_LINES.items():
        path = out_dir / f"Modelfile.{tag}"
        path.write_text(render_modelfile(gguf, line), encoding="utf-8", newline="\n")
        written.append(path)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description="Jaso-Coach Ollama Modelfile 4종 작성")
    parser.add_argument("--gguf", required=True)
    parser.add_argument("--out", default=str(ROOT / "ollama" / "generated"))
    args = parser.parse_args()
    paths = write_modelfiles(args.gguf, Path(args.out))
    for path in paths:
        tag = path.name.removeprefix("Modelfile.")
        print(f"ollama create {tag} -f {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
