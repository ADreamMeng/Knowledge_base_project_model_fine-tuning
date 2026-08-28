"""Build a small, reproducible QLoRA dataset from tourism Markdown files."""

import argparse
import json
import random
import re
from pathlib import Path


SYSTEM = "只能依据检索资料回答；资料不足时说明无法确认；回答末尾必须标注证据编号。"
QUESTION_TEMPLATES = [
    "根据资料，介绍一下{city}的{topic}。",
    "去{city}旅游时，关于{topic}有哪些信息或建议？",
    "资料中如何说明{city}的{topic}？",
]


def parse_sections(path: Path, root: Path):
    text = path.read_text(encoding="utf-8")
    title_match = re.search(r"^#\s+(.+)$", text, re.MULTILINE)
    document_title = title_match.group(1).strip() if title_match else path.stem
    city = re.sub(r"(交通指南|景点推荐|线路推荐|美食推荐|住宿推荐)$", "", document_title)
    matches = list(re.finditer(r"^###\s+(.+?)\s*$", text, re.MULTILINE))
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        body = text[match.end():end]
        body = re.split(r"^##\s+", body, maxsplit=1, flags=re.MULTILINE)[0]
        body = re.sub(r"\n{3,}", "\n\n", body).strip()
        if len(body) < 45:
            continue
        body = body[:700].rsplit("。", 1)[0] + "。" if len(body) > 700 else body
        yield {
            "city": city,
            "topic": match.group(1).strip(),
            "content": body,
            "source_file": str(path.relative_to(root)).replace("\\", "/"),
            "document_title": document_title,
        }


def make_answer(content: str):
    paragraphs = [item.strip() for item in content.split("\n") if item.strip()]
    answer = "\n".join(paragraphs[:2])
    return f"{answer} [S1]"


def make_sample(section, index):
    question = QUESTION_TEMPLATES[index % len(QUESTION_TEMPLATES)].format(
        city=section["city"], topic=section["topic"]
    )
    context = f"[S1] 来源：{section['document_title']} / {section['topic']}\n{section['content']}"
    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"问题：{question}\n\n检索资料：\n{context}"},
            {"role": "assistant", "content": make_answer(section["content"])},
        ],
        "source_file": section["source_file"],
        "source_topic": section["topic"],
    }


def make_refusal(question_section, evidence_section):
    question = f"根据资料，介绍一下{question_section['city']}的{question_section['topic']}。"
    context = f"[S1] 来源：{evidence_section['document_title']} / {evidence_section['topic']}\n{evidence_section['content']}"
    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"问题：{question}\n\n检索资料：\n{context}"},
            {"role": "assistant", "content": "根据提供的检索资料，无法确认该问题的答案。"},
        ],
        "source_file": evidence_section["source_file"],
        "source_topic": evidence_section["topic"],
    }


def write_jsonl(path: Path, samples):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for index, sample in enumerate(samples, 1):
            sample = {"id": f"{path.stem}-{index:03d}", **sample}
            file.write(json.dumps(sample, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Build small tourism SFT datasets.")
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--output-dir", default="data/custom")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    source_dir = Path(args.source_dir)
    sections = [section for path in source_dir.rglob("*.md") for section in parse_sections(path, source_dir)]
    if len(sections) < 84:
        raise ValueError(f"Need at least 84 usable sections, found {len(sections)}")
    random.Random(args.seed).shuffle(sections)

    sizes = {"train": 60, "validation": 12, "test": 12}
    offset = 0
    output_dir = Path(args.output_dir)
    for split, size in sizes.items():
        selected = sections[offset:offset + size - 2]
        samples = [make_sample(section, index) for index, section in enumerate(selected)]
        questions = sections[offset + size - 2:offset + size]
        evidence = sections[-(offset + size):-(offset + size - 2) or None]
        samples.extend(make_refusal(question, context) for question, context in zip(questions, evidence))
        write_jsonl(output_dir / f"{split}.jsonl", samples)
        offset += size
        print(f"{split}: {len(samples)}")


if __name__ == "__main__":
    main()
