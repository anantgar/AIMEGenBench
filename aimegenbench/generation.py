"""Optional bridge for arbitrary generator APIs, SDKs or CLI harnesses."""

import importlib


def load_generator(specification):
    module_name, separator, function_name = specification.partition(":")
    if not separator:
        raise ValueError("Generator hook must be module:function")
    function = getattr(importlib.import_module(module_name), function_name)
    if not callable(function):
        raise ValueError("Generator hook is not callable")
    return function


def generate_one(generator, prompt, index):
    """A hook receives the exact fixed prompt; it owns provider defaults."""
    output = generator(prompt=prompt, index=index)
    if isinstance(output, str):
        return {"problem": output}
    if isinstance(output, dict) and isinstance(output.get("problem"), str):
        return {"problem": output["problem"], "metadata": output.get("metadata", {})}
    raise ValueError(
        "Generator hook must return text or {problem: text, metadata: ...}"
    )


def batch_prompt(prompt, count):
    """Only output count/format changes; no topic or diversity conditioning."""
    if count == 1:
        return prompt
    return (
        prompt + f"\n\nFor this request, create {count} problems instead of one. "
        f"Return only a JSON array of {count} problem-statement strings, "
        "without explanations or solutions."
    )


def parse_generated(output, count):
    """Keep valid slots; preserve shortages/extras separately in the raw record."""
    from .provider import parse_json

    if count == 1:
        if isinstance(output, str):
            return [{"problem": output}]
        if isinstance(output, dict) and isinstance(output.get("problem"), str):
            return [
                {"problem": output["problem"], "metadata": output.get("metadata", {})}
            ]
        return []
    if isinstance(output, str):
        try:
            output = parse_json(output)
        except (ValueError, TypeError):
            return []
    if isinstance(output, dict):
        output = output.get("problems", [])
    if not isinstance(output, list):
        return []
    items = []
    for value in output:
        if isinstance(value, str):
            items.append({"problem": value})
        elif isinstance(value, dict) and isinstance(value.get("problem"), str):
            items.append(
                {"problem": value["problem"], "metadata": value.get("metadata", {})}
            )
        else:
            items.append(None)  # Keep slot identity; never shift later outputs.
    return items
