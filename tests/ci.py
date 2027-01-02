"""Run the same native checks locally and in a GitHub Actions matrix job."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

import pybind11

from reproducibility import compare_files, configurations, record, thread_counts


def run(*args):
    print('+', *args, flush=True)
    subprocess.run(args, check=True)


def report_slowest_tests(report, summary):
    cases = ET.parse(report).findall('testcase')
    durations = [(float(case.attrib['time']), case.attrib['name'])
                 for case in cases if case.get('status') == 'run']
    with open(summary, 'a', encoding='utf-8') as stream:
        print('### Slowest native C++ tests', file=stream)
        print('| Test | Seconds |', file=stream)
        print('| --- | ---: |', file=stream)
        for seconds, name in sorted(durations, reverse=True)[:5]:
            print(f'| `{name}` | {seconds:.3f} |', file=stream)


def check(config, build_only):
    name = config['name']
    build = Path('build/ci') / name
    prefix = (build / 'installed').resolve()
    consumer = build / 'consumer'
    native = ['cmake', '--build', build, '--config', 'Release', '--parallel', '4']
    tests = ['ctest', '-C', 'Release', '--output-on-failure', '--no-tests=error', '--timeout', '300']
    compiler = config['cxx']
    if config['tool'] == 'macos-gcc':
        brew = subprocess.check_output(['brew', '--prefix', 'gcc'], text=True).strip()
        compiler, = (Path(brew) / 'bin').glob('g++-[0-9]*')
    if compiler:
        os.environ['CXX'] = str(compiler)
    run('cmake', '-S', '.', '-B', build, '-DCMAKE_BUILD_TYPE=Release', '-DUSE_NATIVE=OFF',
        '-DMIXDEX_BUILD_TESTS=ON', '-DMIXDEX_BUILD_PYTHON=ON',
        f"-DUSE_OPENMP={'ON' if config['openmp'] else 'OFF'}",
        f'-DPython3_EXECUTABLE={sys.executable}', f'-Dpybind11_DIR={pybind11.get_cmake_dir()}')
    if sys.platform == 'win32' and config['openmp']:
        shutil.copy2(os.environ['MIXDEX_OMP_DLL'], build)
    run(*native)
    if build_only:
        return []
    report = build.resolve() / 'ctest.xml'
    summary = os.environ.get('GITHUB_STEP_SUMMARY')
    options = ['--output-junit', report] if summary else []
    run(*tests, '--test-dir', build, *options)
    if summary:
        report_slowest_tests(report, summary)
    os.environ['MIXDEX_BUILD_DIR'] = str(build.resolve())
    run(sys.executable, '-m', 'pytest', '-q')
    record(name, build)
    run('cmake', '--install', build, '--config', 'Release', '--prefix', prefix,
        '--component', 'CppDevelopment')
    run('cmake', '-S', 'tests/install', '-B', consumer, '-DCMAKE_BUILD_TYPE=Release',
        f'-DCMAKE_PREFIX_PATH={prefix}')
    run('cmake', '--build', consumer, '--config', 'Release', '--parallel', '4')
    run(*tests, '--test-dir', consumer)
    return [build / 'snapshots' / f'{name}-{count}.jsonl' for count in thread_counts(config)]


def main():
    os.chdir(Path(__file__).resolve().parents[1])
    os.environ.update(OMP_WAIT_POLICY='PASSIVE', KMP_BLOCKTIME='0')
    platform = {'darwin': 'macos', 'linux': 'linux', 'win32': 'windows'}[sys.platform]
    available = {c['name']: c for c in configurations() if c['tool'].startswith(platform + '-')}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-only', action='store_true', help='Compile without running checks')
    parser.add_argument('names', nargs='*', help='Configurations: ' + ', '.join(available))
    args = parser.parse_args()
    names = args.names or list(available)
    for name in names:
        if name not in available:
            parser.error(f'Unsupported configuration on {platform}: {name}')
    files = [path for name in names for path in check(available[name], args.build_only)]
    if not args.build_only:
        compare_files(files[0], files)


if __name__ == '__main__':
    main()
