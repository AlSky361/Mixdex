"""Build the serial wheel from a fresh sdist at a stable source path for compiler caches."""
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory


def main():
    build = [sys.executable, '-m', 'build']
    with TemporaryDirectory() as output:
        subprocess.run([*build, '--sdist', '--outdir', output], check=True)
        archive, = Path(output).glob('*.tar.gz')
        sources = Path('build/wheel-source')
        sources.mkdir(parents=True)
        with tarfile.open(archive) as package:
            package.extractall(sources, filter='data')
        project, = sources.iterdir()
        subprocess.run([*build, '--wheel', '--no-isolation', '--outdir',
                        str(Path('dist').resolve()), project], check=True)


if __name__ == '__main__':
    main()
