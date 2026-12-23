#!/usr/bin/env python3
"""Checks the flowcharts in this folder against the scripts. Reads the code only, VapourSynth is not needed.

python docs/flow/check_flow.py [--reviewed PAGE ...]
Exit code 1 if something was found. --reviewed stores the current code state of a page after its chart was reviewed.
"""
import argparse
import ast
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STATE = HERE / 'reviewed.json'
FAMILY_CALLS = {'tool_function', 'pick_tool', 'pick_zsmooth', 'zsmooth_namespace'}
FIXED_FAMILIES = {'get_mv': 'mv', 'mvu_namespace': 'mv', 'get_expr': 'expr', 'get_rg': 'rg'}
NODE = re.compile(r'(\b\w+)\s*(?:\(\["(.*?)"\]\)|\["(.*?)"\]|\{"(.*?)"\})')


class Scripts:
    def __init__(self):
        self.functions, self.names = {}, {}
        for path in sorted(ROOT.glob('*.py')):
            module = path.stem
            tree = ast.parse(path.read_text(encoding='utf-8-sig'))
            names = self.names[module] = {}
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names.update({a.asname or a.name: (a.name, None) for a in node.names})
                elif isinstance(node, ast.ImportFrom) and node.module:
                    names.update({a.asname or a.name: (node.module, a.name) for a in node.names})
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                    self.functions[module, node.name] = node
                    names[node.name] = (module, node.name)

    def called(self, key):
        """Functions of this repository that the function uses."""
        names = self.names[key[0]]
        for node in ast.walk(self.functions[key]):
            target = None
            if isinstance(node, ast.Name):
                target = names.get(node.id)
            elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                module = names.get(node.value.id)
                target = (module[0], node.attr) if module and module[1] is None else None
            if target in self.functions:
                yield target

    def families(self, keys):
        """Tool families the functions can reach, helpers included."""
        found, seen, todo = set(), set(), list(keys)
        while todo:
            key = todo.pop()
            if key in seen:
                continue
            seen.add(key)
            for node in ast.walk(self.functions[key]):
                if isinstance(node, ast.Call):
                    name = getattr(node.func, 'id', getattr(node.func, 'attr', None))
                    if name in FIXED_FAMILIES:
                        found.add(FIXED_FAMILIES[name])
                    elif name in FAMILY_CALLS and len(node.args) > 1 and isinstance(node.args[1], ast.Constant):
                        found.add(node.args[1].value)
            todo += [k for k in self.called(key) if k[1] not in FIXED_FAMILIES]
        return found

    def words(self, keys):
        """Every identifier and every word in a string of the functions and the functions they call directly."""
        found = set()
        for key in {*keys, *(k for key in keys for k in self.called(key))}:
            found.update(re.findall(r'\w+', ast.unparse(self.functions[key])))
        return found

    def state(self, keys):
        """Fingerprint of the code; comments, layout and docstrings do not count."""
        text = []
        for key in keys:
            node = ast.parse(ast.unparse(self.functions[key])).body[0]
            if ast.get_docstring(node) is not None:
                node.body = node.body[1:] or [ast.Pass()]
            text.append(ast.unparse(node))
        return hashlib.sha256('\n'.join(text).encode()).hexdigest()[:16]


def header(text, name):
    line = re.search(rf'^{name}: (.+)$', text, re.M)
    return re.findall(r'`([^`]+)`', line.group(1)) if line else []


def check_chart(chart, known, families):
    nodes = {m.group(1): next(t for t in m.groups()[1:] if t is not None) for m in NODE.finditer(chart)}
    bare = NODE.sub(r'\1', chart)
    for line in bare.splitlines()[1:]:
        for end in re.split(r'\s+--(?:\s.*?\s--)?>\s+', line.strip()):
            if end and end not in nodes:
                yield f'link to undefined box "{end}"'
    for text in nodes.values():
        for group in re.findall(r'\(([a-z0-9_, ]+)\)$', text):
            for family in group.split(', '):
                if family not in families:
                    yield f'tool family "{family}" is not used: {text}'
        for word in re.findall(r'\w+', text):
            if re.search(r'\w[A-Z]|_|[a-zA-Z]\d', word) and word not in known | families:
                yield f'"{word}" does not exist in the code: {text}'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--reviewed', nargs='+', default=[], metavar='PAGE')
    args = parser.parse_args()
    scripts = Scripts()
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    index = (HERE / 'README.md').read_text(encoding='utf-8')
    pages = [p for p in sorted(HERE.glob('*.md')) if p.name != 'README.md']
    found = [f'--reviewed {n}: no such page' for n in args.reviewed if n not in {p.stem for p in pages}]
    for page in pages:
        text, problems = page.read_text(encoding='utf-8'), []
        keys = [tuple(name.split('.')) for name in header(text, 'Covers')]
        missing = [k for k in keys if k not in scripts.functions]
        if missing or not keys:
            found.append(f'{page.name}: ' + (f'no such function: {", ".join(map(".".join, missing))}' if keys else 'no "Covers:" line'))
            continue
        families, listed = scripts.families(keys), set(header(text, 'Tool families'))
        if families != listed:
            problems.append(f'tool families should be: {", ".join(f"`{f}`" for f in sorted(families))}')
        charts = re.findall(r'```mermaid\n(.*?)```', text, re.S)
        if not charts:
            problems.append('no chart')
        for chart in charts:
            problems += check_chart(chart, scripts.words(keys), families)
        if f']({page.name})' not in index:
            problems.append('missing in README.md')
        current = scripts.state(keys)
        if page.stem in args.reviewed:
            state[page.stem] = current
        elif state.get(page.stem) != current:
            problems.append('code changed since the last review, compare the chart, then run --reviewed ' + page.stem)
        found += [f'{page.name}: {p}' for p in problems]
    if args.reviewed:
        stems = {p.stem for p in pages}
        STATE.write_text(json.dumps({k: v for k, v in sorted(state.items()) if k in stems}, indent=2) + '\n')
    print('\n'.join(found) or f'{len(pages)} pages, no findings')
    return bool(found)


if __name__ == '__main__':
    sys.exit(main())
