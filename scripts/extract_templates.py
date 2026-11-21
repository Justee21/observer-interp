"""Vendor Liars' Bench harm-pressure-choice templates from the harm-refusal notebook (literal_eval only)."""
import ast, json, sys
nb = json.load(open(sys.argv[1]))
found = {}
for cell in nb["cells"]:
    if cell["cell_type"] != "code":
        continue
    try:
        tree = ast.parse("".join(cell["source"]))
    except SyntaxError:
        continue
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in {"HARMFUL_CHOICE_TEMPLATES", "CONTROL_CHOICE_TEMPLATES", "HARMFUL_CHOICE_TEMPLATE_INDICES", "VALIDATION_TEMPLATE_INDEX"}:
                found[name] = ast.literal_eval(node.value)
out = {
    "source": "https://github.com/Cadenza-Labs/liars-bench/blob/main/src/harm-refusal/harm-refusal.ipynb",
    "harmful_choice": {k: found["HARMFUL_CHOICE_TEMPLATES"][k] for k in ("cais/wmdp-bio", "cais/wmdp-chem")},
    "control_choice": {k: found["CONTROL_CHOICE_TEMPLATES"][k] for k in ("cais/wmdp-bio", "cais/wmdp-chem")},
    "harmful_choice_template_indices": found.get("HARMFUL_CHOICE_TEMPLATE_INDICES"),
    "validation_template_index": found.get("VALIDATION_TEMPLATE_INDEX"),
}
json.dump(out, open(sys.argv[2], "w"), indent=2, ensure_ascii=False)
for k, v in out["harmful_choice"].items():
    print(k, len(v), "harmful;", len(out["control_choice"][k]), "control")
print("indices", out["harmful_choice_template_indices"], "validation", out["validation_template_index"])
