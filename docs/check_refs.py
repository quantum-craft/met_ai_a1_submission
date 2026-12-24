r"""Check local references in the README and Markdown files under docs/.

Check local files and #L anchors. Python symbols use definition locations and
optional owner names. C++ names are checked as tokens. Comment links have no
symbol name and must point to a comment.

    .venv\Scripts\python.exe docs\check_refs.py

Prints one line per broken reference and exits with status 1 if there is any.
"""
import ast
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LINK = re.compile(r"\[([^\]]+)\]\(([^)#\s]+)(?:#([^)\s]*))?\)")
WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _definitions(source: str) -> dict[int, str]:
    names = {}
    def visit(body, owner=""):
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names[node.lineno] = owner + node.name
                if isinstance(node, ast.ClassDef):
                    visit(node.body, owner + node.name + ".")
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    if isinstance(target, ast.Name):
                        names[node.lineno] = owner + target.id
    visit(ast.parse(source).body)
    return names


def check(document: str) -> tuple[int, list[str]]:
    """Return (number of references checked, problems found) for one Markdown file."""
    with open(document, encoding="utf-8") as f:
        text = f.read()
    checked, problems = 0, []
    sources = {}
    for label, target, anchor in LINK.findall(text):
        if target.startswith(("http://", "https://")):
            continue
        path = os.path.normpath(os.path.join(os.path.dirname(document), target))
        checked += 1
        if not os.path.isfile(path):
            problems.append(f"{os.path.basename(document)}: {target} does not exist")
            continue
        if not anchor or (target.endswith(".md") and not anchor.startswith("L")):
            continue
        if not re.fullmatch(r"L[1-9][0-9]*", anchor):
            problems.append(f"{target}: invalid line anchor #{anchor}")
            continue
        line = int(anchor[1:])
        if path not in sources:
            with open(path, encoding="utf-8") as f:
                raw = f.read()
            sources[path] = raw.splitlines(), _definitions(raw) if path.endswith(".py") else None
        source, names = sources[path]
        words = WORD.findall(label)
        if line > len(source):
            problems.append(f"{os.path.basename(document)}: {target} has no line {line}")
            continue
        row = source[line - 1].strip()
        if not words:
            valid = row.startswith(("#", "//"))
        elif names is not None:
            expected = label.strip("`").split()[-1]
            actual = names.get(line, "")
            valid = expected == actual or ("." not in expected and expected == actual.split(".")[-1])
        else:
            valid = words[-1] in WORD.findall(row.split("//", 1)[0])
        if not valid:
            problems.append(f"{os.path.basename(document)}: {label} is not on line {line} of {target}")
    return checked, problems


def main() -> int:
    total, problems = 0, []
    root = os.path.dirname(HERE)
    report = os.path.join(HERE, "實作報告.md")
    documents = [os.path.join(root, "README.md"), report]
    for directory, _, files in os.walk(HERE):
        for name in sorted(files):
            path = os.path.join(directory, name)
            if name.endswith(".md") and path != report:
                documents.append(path)
    for path in documents:
        if not os.path.isfile(path):
            problems.append(f"{os.path.basename(path)}: required document missing")
            continue
        n, bad = check(path)
        total += n
        problems += bad
    for line in problems:
        print(line)
    print(f"{total} references checked, {len(problems)} broken")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
