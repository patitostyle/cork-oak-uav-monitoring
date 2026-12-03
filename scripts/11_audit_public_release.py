"""Audit the code-only release tree without reading private research inputs."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]
TEXT_TYPES={'.py','.md','.txt','.json','.cff'}
CONTACT='tomas.herrero.tejedor@upm.es'


def audit(root=ROOT):
    findings=[];count=0
    for path in sorted(root.rglob('*')):
        if not path.is_file():
            continue
        relative=path.relative_to(root)
        if '.git' in relative.parts:
            continue
        count+=1
        if relative.parts[0] in ['data','results'] and relative.as_posix() not in ['data/README.md','results/README.md']:
            findings.append(f'Restricted folder contains a file: {relative.as_posix()}')
        if path.suffix not in TEXT_TYPES and path.name!='.gitignore':
            findings.append(f'Unapproved file type: {relative.as_posix()}')
            continue
        try:
            text=path.read_text(encoding='utf-8')
        except UnicodeDecodeError:
            findings.append(f'Non-text payload: {relative.as_posix()}')
            continue
        # Patterns are assembled to avoid reporting the auditor's own literals.
        if re.search(r'[A-Za-z]'+':'+r'[/\\]',text) or re.search('/'+r'(?:Users|home)/[^\s]+',text):
            findings.append(f'Absolute local path: {relative.as_posix()}')
        if re.search(r'\bP[0-9]'+r'_[0-9]{3}\b',text):
            findings.append(f'Embedded individual identifier: {relative.as_posix()}')
        for address in re.findall(r'[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}',text):
            if address!=CONTACT:
                findings.append(f'Unapproved email: {relative.as_posix()}')
        if re.search(r'(?:gh'+'p_|github_'+'pat_|sk-'+'proj-)[A-Za-z0-9_]{12,}',text):
            findings.append(f'Possible credential: {relative.as_posix()}')
        if path.suffix=='.py':
            try:
                compile(text,str(relative),'exec')
            except SyntaxError as exc:
                findings.append(f'Python syntax error: {relative.as_posix()}:{exc.lineno}')
        if path.suffix=='.json':
            try:
                json.loads(text)
            except json.JSONDecodeError:
                findings.append(f'Invalid JSON: {relative.as_posix()}')
    return {'files_checked':count,'passed':not findings,'findings':findings,
        'scope':'Static code-only privacy and syntax checks; no data access or model fitting.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',help='Optional relative JSON report path outside the public release folder.')
    args=parser.parse_args()
    result=audit()
    print(json.dumps(result,indent=2))
    if args.output:
        path=Path(args.output)
        if path.is_absolute():
            parser.error('Use a relative report path.')
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    raise SystemExit(0 if result['passed'] else 1)


if __name__=='__main__':
    main()
