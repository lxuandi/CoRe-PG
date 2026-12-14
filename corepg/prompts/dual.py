"""Verbatim GRPO prompt and balanced JSON extraction for dual-field inference."""
import ast
import json

def format_dataset(example):
    prompt = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>

        You are a process model extractor.
        
        Given a natural language description of a business process, output a structured JSON containing:
        - "prg": process graph
        - "org": textual description
        
        IMPORTANT:
        - Output ONLY valid JSON
        - Do NOT output explanation
        - Do NOT output markdown
        - JSON must be complete
        - End your output EXACTLY with }}
        - Do NOT generate anything after }}
        
        <|eot_id|><|start_header_id|>user<|end_header_id|>
        
        {example['input']}<|eot_id|><|start_header_id|>assistant<|end_header_id|>
    """

    return {
        "prompt": prompt,
        "target": example["target"],
        "input": example["input"],
    }


def balanced_object(text: str):
    for start, char in enumerate(text):
        if char != "{":
            continue
        depth, quote, escaped = 0, None, False
        for index in range(start, len(text)):
            current = text[index]
            if quote is not None:
                if escaped:
                    escaped = False
                elif current == "\\":
                    escaped = True
                elif current == quote:
                    quote = None
                continue
            if current in ('"', "'"):
                quote = current
            elif current == "{":
                depth += 1
            elif current == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start:index + 1]
                    for kind, parser in (("json", json.loads), ("python_literal", ast.literal_eval)):
                        try:
                            value = parser(candidate)
                        except (ValueError, SyntaxError, TypeError, RecursionError):
                            continue
                        if isinstance(value, dict):
                            return value, kind
                    break
    return None, None
