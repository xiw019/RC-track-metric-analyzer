"""Show every change to the desktop HTTP contract as a reviewable text diff.

Regenerate after an intended change: cd tests && PYTHONPATH=.. python -B test_api_contract.py update
"""
import os
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest.mock import patch

from src.web.api import create_api

SNAPSHOT = Path(__file__).with_name('api_contract.txt')
CLIENT = Path(__file__).resolve().parents[1] / 'frontend/src'
UPDATE = 'cd tests && PYTHONPATH=.. python -B test_api_contract.py update'


def kind(schema):
    if '$ref' in schema:
        return schema['$ref'].rsplit('/', 1)[-1]
    if any(key in schema for key in ('anyOf', 'oneOf', 'allOf')):
        options = schema.get('anyOf') or schema.get('oneOf') or schema['allOf']
        return '|'.join(sorted(kind(option) for option in options))
    if schema.get('type') == 'array':
        return kind(schema.get('items', {})) + '[]'
    return schema.get('type', 'any')


def contract():
    """List each operation with its parameters, then each request model with its fields."""
    with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, RC_STUDIO_DATA=root):
        spec = create_api(desktop=True, serve_frontend=False).openapi()
    lines = []
    for path, operations in sorted(spec['paths'].items()):
        for method, operation in sorted(operations.items()):
            params = sorted(f"{p['in']}:{p['name']}{'' if p.get('required') else '?'}:{kind(p['schema'])}"
                            for p in operation.get('parameters', ()))
            for media, body in sorted(operation.get('requestBody', {}).get('content', {}).items()):
                params.append(f"body:{media}:{kind(body['schema'])}")
            lines.append(' '.join([method.upper(), path, *params]))
    for name, model in sorted(spec.get('components', {}).get('schemas', {}).items()):
        required = model.get('required', ())
        fields = sorted(f"{field}{'' if field in required else '?'}:{kind(schema)}"
                        for field, schema in model.get('properties', {}).items())
        lines.append(' '.join(['MODEL', name, *fields]))
    return lines


def client_paths():
    """Yield the API path fragments written literally in the client, with expressions as {}."""
    piece = r'"[^"\n]*"|`[^`\n]*`'
    chain = re.compile(rf'(?:{piece})(?:\s*\+\s*(?:{piece}|[\w.()]+))*')
    for source in sorted(CLIENT.rglob('*.ts*')):
        if '.test.' in source.name:
            continue
        for found in chain.finditer(source.read_text(encoding='utf8')):
            text = re.sub(r'\$\{[^}]*\}', '{}', found.group())
            text = re.sub(r'["`]\s*\+\s*[\w.()]+\s*(\+\s*["`]|$)', '{}', text).strip('"`')
            text = text.removeprefix('/api').split('?')[0].rstrip('/')
            if re.fullmatch(r'(/([\w-]+|\{\}))+', text) and not text.startswith('/{}'):
                yield source.relative_to(CLIENT).as_posix(), text.split('/')[1:]


class ContractTests(unittest.TestCase):
    def test_contract_matches_the_reviewed_snapshot(self):
        self.maxDiff = None
        self.assertEqual(contract(), SNAPSHOT.read_text(encoding='utf8').splitlines(),
                         f'The HTTP contract changed. Review the diff, then regenerate with: {UPDATE}')

    def test_client_path_literals_exist_in_the_contract(self):
        # Methods and paths assembled across statements are outside this static check.
        served = [re.sub(r'\{[^}]*\}', '{}', line.split()[1]).split('/')[2:]
                  for line in contract() if not line.startswith('MODEL')]
        found = list(client_paths())
        self.assertGreater(len(found), 80, 'The client scan no longer finds API paths.')
        for source, parts in found:
            size = len(parts)
            match = any(all(a == b or '{}' in (a, b) for a, b in zip(parts, path[start:start + size]))
                        for path in served for start in range(len(path) - size + 1))
            self.assertTrue(match, f"{source} requests /{'/'.join(parts)}, which the API does not serve.")


if __name__ == '__main__':
    if sys.argv[1:] == ['update']:
        SNAPSHOT.write_text('\n'.join(contract()) + '\n', encoding='utf8')
    else:
        unittest.main()
