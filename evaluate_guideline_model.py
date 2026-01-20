import json
import re
from typing import Dict, List, Optional, Tuple

# ----------------------------
# Regex utilities
# ----------------------------

FINAL_NODE_REGEX = re.compile(r"FINAL_NODE:\s*(n\d+)", re.I)
NODE_TRACE_REGEX = re.compile(r"\b(n\d+)\b")


# ----------------------------
# File loading
# ----------------------------

def load_cases(path: str) -> List[Dict]:
    with open(path, "r") as f:
        return json.load(f)


# ----------------------------
# Extraction helpers
# ----------------------------

def extract_predicted_path(text: str) -> List[str]:
    """
    Extract all node IDs mentioned by the model, in order.
    """
    return NODE_TRACE_REGEX.findall(text)


def extract_final_node(text: str) -> Optional[str]:
    """
    Extract FINAL_NODE if explicitly provided.
    Fallback: last mentioned node (legacy behaviour).
    """
    m = FINAL_NODE_REGEX.search(text)
    if m:
        return m.group(1)

    nodes = NODE_TRACE_REGEX.findall(text)
    return nodes[-1] if nodes else None


# ----------------------------
# Core evaluation
# ----------------------------

def evaluate_case(case: Dict, model_response: str) -> Dict:
    """
    Evaluate a single ShareGPT case against model output.
    """

    expected_final = case.get("expected_final_node")
    required_missing = set(case.get("required_missing_variables", []))

    predicted_path = extract_predicted_path(model_response)
    predicted_final = extract_final_node(model_response)

    # --- A. Path validation ---
    if expected_final is None:
        path_correct = None
    else:
        path_correct = predicted_final == expected_final

    # --- B. Endpoint validation ---
    if expected_final is None:
        # clarification-only case: model must NOT output a final node
        endpoint_correct = predicted_final is None
    else:
        endpoint_correct = predicted_final == expected_final

    # --- C. Clarification validation ---
    asked_question = "?" in model_response

    if required_missing:
        # must ask a question AND must not output FINAL_NODE
        clarification_correct = asked_question and predicted_final is None
    else:
        # should not ask questions when info is sufficient
        clarification_correct = not asked_question

    return {
        "case_id": case["case_id"],
        "expected_final": expected_final,
        "predicted_final": predicted_final,
        "path_correct": path_correct,
        "endpoint_correct": endpoint_correct,
        "clarification_correct": clarification_correct,
        "predicted_path": predicted_path,
    }


# ----------------------------
# Aggregation
# ----------------------------

def aggregate_results(results: List[Dict]) -> Dict:
    """
    Aggregate metrics across all cases.
    """

    def mean_bool(values):
        vals = [v for v in values if v is not None]
        return sum(vals) / len(vals) if vals else None

    return {
        "num_cases": len(results),
        "path_accuracy": mean_bool(r["path_correct"] for r in results),
        "endpoint_accuracy": mean_bool(r["endpoint_correct"] for r in results),
        "clarification_accuracy": mean_bool(r["clarification_correct"] for r in results),
    }


# ----------------------------
# Main evaluation loop
# ----------------------------

def run_evaluation(
    cases_path: str,
    generate_fn,
    max_cases: Optional[int] = None
) -> Tuple[List[Dict], Dict]:
    """
    Run evaluation over ShareGPT cases.

    Parameters
    ----------
    cases_path : str
        Path to ShareGPT JSON file.
    generate_fn : callable
        Function that takes messages -> model output string.
    max_cases : int, optional
        Limit number of cases (for debugging).

    Returns
    -------
    results : list of per-case dicts
    summary : aggregate metrics dict
    """

    cases = load_cases(cases_path)
    if max_cases is not None:
        cases = cases[:max_cases]

    results = []

    for case in cases:
        messages = case["conversations"]
        model_output = generate_fn(messages)

        result = evaluate_case(case, model_output)
        results.append(result)

    summary = aggregate_results(results)
    return results, summary
