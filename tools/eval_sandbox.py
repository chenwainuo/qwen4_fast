"""Disposable Linux execution environment for generated Python in offline benchmarks."""
import re
import shutil
import subprocess
import tempfile
from decimal import Decimal
from pathlib import Path


# Apply limits after namespace setup. No model text is interpreted by the host.
_RUNNER = '''
import resource, sys
for key, n in [(resource.RLIMIT_AS, 1024**3), (resource.RLIMIT_NPROC, 1),
               (resource.RLIMIT_FSIZE, 2**20), (resource.RLIMIT_NOFILE, 64),
               (resource.RLIMIT_CORE, 0)]:
    resource.setrlimit(key, (n, n))
sys.stderr.write('ready\\n')
sys.stderr.flush()
sys.argv = sys.argv[1:]
import runpy
runpy.run_path(sys.argv[0], run_name='__main__')
'''


def run_python(source, *, stdin='', timeout=5, files=None):
    """Return (exit status, stdout). Refuse to grade if isolation cannot start."""
    bwrap = shutil.which('bwrap')
    if not bwrap or not Path('/usr/bin/python3').is_file():
        raise RuntimeError('Python grading requires Linux bubblewrap and /usr/bin/python3')
    with tempfile.TemporaryDirectory() as work, tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        program = Path(work) / 'grade.py'
        program.write_text(source, encoding='utf-8')
        cmd = [bwrap, '--unshare-all', '--unshare-user', '--disable-userns', '--die-with-parent',
               '--new-session', '--cap-drop', 'ALL', '--clearenv',
               '--ro-bind', '/usr/bin/python3', '/usr/bin/python3',
               '--ro-bind', '/usr/lib', '/usr/lib', '--ro-bind-try', '/lib', '/lib',
               '--ro-bind-try', '/lib64', '/lib64', '--proc', '/proc', '--dev', '/dev',
               '--size', '16777216', '--tmpfs', '/tmp', '--chdir', '/tmp',
               '--ro-bind', str(program), '/grade.py']
        if files is not None:
            cmd.extend(['--ro-bind', str(files), '/inputs'])
        cmd.extend(['/usr/bin/python3', '-ISB', '-c', _RUNNER, '/grade.py'])
        proc = subprocess.run(cmd, input=stdin.encode(), stdout=out, stderr=err, timeout=timeout, env={})
        err.seek(0)
        if err.readline(64) != b'ready\n':
            raise RuntimeError('Isolated Python failed to start. Check bubblewrap and unprivileged user namespaces.')
        out.seek(0)
        return proc.returncode, out.read(2**20).decode('utf-8', errors='replace')


def check_humaneval_solution(prompt_code, completion_text, test_code, entry_point, timeout_s=5.0):
    text = completion_text.split('</think>', 1)[-1]
    block = re.search(r'```(?:python|py)\s*\n(.*?)```', text, re.S | re.I) or re.search(r'```\s*\n(.*?)```', text, re.S)
    body = block[1] if block else text.split('```')[0]
    if re.search(rf'^\s*def\s+{re.escape(entry_point)}\b', body, re.M):
        program = prompt_code + '\n' + body
    else:
        body = body.lstrip('\r\n')
        if not body.startswith((' ', '\t')):
            body = '\n'.join('    ' + line if line.strip() else line for line in body.splitlines())
        program = prompt_code + body
    # Load the submitted function as a module so example scripts do not run.
    program = "__name__ = 'candidate'\n" + program + '\n\n' + test_code + f'\ncheck({entry_point})\n'
    try:
        rc, out = run_python(program + "print('\\n__checks_completed__')\n", timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return False, 'Timeout'
    if rc or not out.endswith('\n__checks_completed__\n'):
        return False, 'Tests failed or did not complete'
    return True, ''


def extract_gsm8k_number(text, *, diagnostic=False):
    """Score only a complete final fixed-point answer. Bare numbers are diagnostic only."""
    text = text.rsplit('</think>', 1)[-1].strip()
    if '<think>' in text:
        return None
    boxed = re.search(r'\\boxed\{([^{}]*)\}\s*(?:\$\$?|\\[)\]])?\.?\Z', text)
    marker = re.search(r'(?<!#)####[ \t]*([^\r\n]*)\Z', text)
    if boxed:
        value = boxed[1].strip().replace(r'\$', '$')
    elif marker:
        value = marker[1]
    elif diagnostic and '####' not in text and r'\boxed' not in text and text:
        value = text.split()[-1].removesuffix('.')
    else:
        return None
    if re.fullmatch(r'(?:[+-]?\$?|\$[+-])(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?', value):
        return value.replace(',', '').replace('$', '')
    return None


def norm_num(value):
    """Canonicalize extracted fixed-point literals without rounding close answers together."""
    if value is None:
        return None
    value = value.strip()
    if not re.fullmatch(r'[+-]?\d+(?:\.\d+)?', value):
        return value
    number = Decimal(value)
    if not number:
        return '0'
    literal = str(number) if '.' not in value else format(number, 'f').rstrip('0').rstrip('.')
    return literal
