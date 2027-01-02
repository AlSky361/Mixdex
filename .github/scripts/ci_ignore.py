"""Skip builds only when the base revision allows every changed path."""

import json
from pathlib import Path
import sys

from pathspec import GitIgnoreSpec


def can_skip(files, rules):
    # The GitHub compare API returns at most 300 files.
    if not isinstance(files, list) or not 0 < len(files) < 300:
        return False

    def ignored(path):
        return (isinstance(path, str) and bool(path)
                and path != '.ciignore'
                and not path.startswith(('.github/workflows/', '.github/scripts/'))
                and rules.match_file(path))

    for change in files:
        if not ignored(change.get('filename')):
            return False
        if change.get('status') == 'renamed':
            if not ignored(change.get('previous_filename')):
                return False
        elif change.get('status') not in ('added', 'modified', 'removed'):
            return False
    return True


if __name__ == '__main__':
    config, changes = map(Path, sys.argv[1:])
    spec = GitIgnoreSpec.from_lines(config.read_text(encoding='utf-8').splitlines())
    comparison = json.loads(changes.read_bytes())
    sys.exit(0 if can_skip(comparison.get('files'), spec) else 1)
