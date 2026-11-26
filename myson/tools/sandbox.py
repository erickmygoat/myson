"""Bounded code execution for the myson agent.

The model's ``python`` tool runs here. Each snippet runs in a fresh child interpreter with
two layers around it:

1. **The operating system (Windows).** The child starts suspended inside a Job Object, is
   resumed only once it is in the job, and the job allows exactly one process: the child
   cannot start any other program. The job also caps memory (``MYSON_EXEC_MEM_MB``, 512 MB
   by default) and kills everything in it when the run ends or times out, so a timeout is a
   real timeout even if the code tried to leave something running. On POSIX the child gets
   its own session, rlimits (CPU, address space, file size, no core dumps) and is killed by
   process group on timeout.
2. **A guard inside the child.** Before the snippet runs, an audit hook is installed that
   refuses, with a ``PermissionError`` the model can read:
     * writing, deleting, renaming or creating anything outside the sandbox folder;
     * reading or listing files outside the sandbox folder and the Python installation;
     * opening sockets (no network; ``MYSON_EXEC_ALLOW_NETWORK=1`` lifts this);
     * starting programs, killing processes, loading native libraries (``ctypes``), the
       registry, links and junctions, and the tracing / gc introspection a snippet would
       need to reach the guard itself.
   The guard keeps its settings in default arguments and calls C functions only, so a
   snippet cannot monkeypatch ``os.path`` to fool it.

Also: output is UTF-8 (``-X utf8``; ``-I`` makes the child ignore ``PYTHONIOENCODING``),
stdout and stderr are merged and truncated to ``max_output`` characters, and the child runs
``python -I -B`` (isolated: no user site-packages, no environment ``PYTHON*`` variables, no
current-directory imports, no bytecode files) with a minimal environment.

Honest boundary. Layer 1 is enforced by Windows and holds against hostile code. Layer 2 is
an in-process guard: it stops the model's well-meaning or prompt-injected code from reading
your files, phoning home or editing myson's own memory and review queue, but a determined
attacker with a native-code exploit in a C extension could get past it. Real file-system
and network isolation for hostile code needs an OS sandbox (Windows Sandbox, a VM, WSL or a
container); that is roadmap item 3.3.
"""
from __future__ import annotations

import logging
import os
import subprocess
import sys
import tempfile

_log = logging.getLogger(__name__)

DEFAULT_TIMEOUT = float(os.environ.get("MYSON_EXEC_TIMEOUT", "10"))
DEFAULT_MAX_OUTPUT = int(os.environ.get("MYSON_EXEC_MAX_OUTPUT", "10000"))
# Memory cap for the child, in MB: a Job Object limit on Windows, RLIMIT_AS on POSIX.
DEFAULT_MEM_MB = int(os.environ.get("MYSON_EXEC_MEM_MB", "512"))
ALLOW_NETWORK = os.environ.get("MYSON_EXEC_ALLOW_NETWORK", "0") in ("1", "true", "True")


def sandbox_dir() -> str:
    """The jail directory. Relative file I/O from executed code lands here.

    Defaults to ``<cwd>/.myson_sandbox`` so multi-step workflows can build on
    files they wrote earlier; override with ``MYSON_SANDBOX_DIR``.
    """
    d = os.environ.get("MYSON_SANDBOX_DIR") or os.path.join(os.getcwd(), ".myson_sandbox")
    os.makedirs(d, exist_ok=True)
    return os.path.abspath(d)


def _child_env(jail: str) -> dict:
    """A minimal environment for the child: what the interpreter needs to start, with HOME
    and the temp folders pointed at the jail."""
    env = {k: os.environ[k] for k in ("PATH",) if k in os.environ}
    if os.name == "nt":
        # Windows needs these to load the C runtime / resolve the interpreter.
        for k in ("SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "NUMBER_OF_PROCESSORS",
                  "PROCESSOR_ARCHITECTURE", "PATHEXT"):
            if k in os.environ:
                env[k] = os.environ[k]
    else:
        for k in ("LANG", "LC_ALL", "LC_CTYPE"):
            if k in os.environ:
                env[k] = os.environ[k]
    env["HOME"] = jail
    env["USERPROFILE"] = jail
    env["TEMP"] = jail
    env["TMP"] = jail
    return env


def _posix_limits(mem_mb: int, cpu_s: float):
    """Return a ``preexec_fn`` that caps the child's resources, or ``None`` when
    unavailable (Windows, or ``resource`` missing)."""
    if os.name != "posix":
        return None
    try:
        import resource  # POSIX only
    except Exception:  # pragma: no cover - defensive
        return None

    def _apply():  # pragma: no cover - runs only in the POSIX child process
        for lim, val in ((resource.RLIMIT_CPU, max(1, int(cpu_s) + 1)),
                         (resource.RLIMIT_AS, max(64, mem_mb) * 1024 * 1024),
                         (resource.RLIMIT_FSIZE, 50 * 1024 * 1024),
                         (resource.RLIMIT_CORE, 0)):
            try:
                resource.setrlimit(lim, (val, val))
            except Exception:
                pass

    return _apply


def _truncate(text: str, limit: int) -> str:
    if text is None:
        return ""
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[truncated, {len(text) - limit} more chars]"


# --- layer 2: the guard installed in the child before the snippet runs -------------------
# Runs as `python -I -B -X utf8 -c _GUARD <script> <jail> <net 0|1>`. Everything the hook
# needs is bound as a default argument, so nothing a snippet can reach changes its behaviour.
_GUARD = r'''
def _install(script, jail, net_flag):
    import sys, os
    win = os.name == "nt"
    if win:
        import nt
        full = nt._getfullpathname
    else:
        full = os.path.abspath
    sep = "\\" if win else "/"

    import pathlib
    # Path objects the guard trusts: plain str/bytes, or the stdlib's own pathlib classes
    # (exact types; a user subclass could answer one thing to the guard and another to the
    # OS). The classes themselves are protected from patching below.
    path_types = tuple({type(pathlib.Path("x")), type(pathlib.PurePath("x")),
                        pathlib.PurePosixPath, pathlib.PureWindowsPath})
    # Python raises no audit event when a class attribute is replaced, so a snippet could
    # patch pathlib; the guard notices instead. With these two unpatched, a Path converts
    # to the string the OS already used (pathlib caches it on the instance).
    path_snap = {t: (getattr(t, "__fspath__"), getattr(t, "__str__")) for t in path_types}
    protected_modules = ("pathlib", "os", "posixpath", "ntpath", "io", "_io", "builtins",
                         "importlib", "zipimport", "codecs", "genericpath")

    def norm(p, _fspath=os.fspath, _full=full, _str=str, _bytes=bytes, _type=type,
             _snap=path_snap, _getattr=getattr, _isinst=isinstance, _win=win,
             _PE=PermissionError):
        if not _isinst(p, (_str, _bytes)):
            t = _type(p)
            if t not in _snap:
                raise _PE("sandbox: only plain str, bytes or pathlib paths are allowed here")
            f, s = _snap[t]
            if _getattr(t, "__fspath__") is not f or _getattr(t, "__str__") is not s:
                raise _PE("sandbox: pathlib has been modified; path refused")
            p = _fspath(p)
        if _isinst(p, _bytes):
            p = p.decode("utf-8", "surrogateescape")
        p = _full(p)
        return p.replace("/", "\\").lower() if _win else p

    def inside(p, roots, _sep=sep):
        for r in roots:
            if p == r or p.startswith(r if r.endswith(_sep) else r + _sep):
                return True
        return False

    jail_n = norm(jail)
    roots = []
    for r in (sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix,
              os.path.dirname(sys.executable)):
        if r:
            n = norm(r)
            if n not in roots:
                roots.append(n)
    read_ok = (jail_n,) + tuple(roots)
    write_ok = (jail_n,)
    wflags = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC
    write_events = frozenset({
        "os.remove", "os.rmdir", "os.mkdir", "os.rename", "os.replace", "os.chmod",
        "os.chown", "os.truncate", "os.utime", "os.chflags", "os.lchflags", "os.setxattr",
        "os.removexattr", "shutil.rmtree", "shutil.copyfile", "shutil.copymode",
        "shutil.copystat", "shutil.copytree", "shutil.move", "shutil.chown",
        "shutil.make_archive", "shutil.unpack_archive"})
    list_events = frozenset({"os.listdir", "os.scandir", "glob.glob", "glob.glob/2",
                             "os.chdir", "sqlite3.connect"})
    blocked = frozenset({
        "subprocess.Popen", "os.system", "os.exec", "os.spawn", "os.posix_spawn", "os.fork",
        "os.forkpty", "os.startfile", "os.kill", "os.killpg", "os.symlink", "os.link",
        "signal.pthread_kill", "pty.spawn", "_winapi.CreateProcess", "_winapi.CreateJunction",
        "_winapi.OpenProcess", "_winapi.TerminateProcess", "_winapi.CreateNamedPipe",
        "sys.settrace", "sys.setprofile", "sys._settraceallthreads",
        "sys._setprofileallthreads", "gc.get_objects", "gc.get_referrers",
        "gc.get_referents", "sqlite3.load_extension", "sqlite3.enable_load_extension",
        "webbrowser.open", "os.add_dll_directory"})
    blocked_prefixes = ("ctypes.", "winreg.", "sys.monitoring", "_ctypes")
    # sqlite3: ATTACH DATABASE opens any path from inside SQLite's C code, which raises no
    # audit event, so the module itself is refused.
    deny_modules = frozenset({"ctypes", "_ctypes", "winreg", "_winreg", "_posixsubprocess",
                              "sqlite3", "_sqlite3"})
    install = tuple(roots)
    net_ok = net_flag == "1"

    def hook(event, args, _norm=norm, _inside=inside, _read=read_ok, _write=write_ok,
             _wflags=wflags, _wev=write_events, _lev=list_events, _blk=blocked,
             _bpre=blocked_prefixes, _deny=deny_modules, _net=net_ok, _str=str, _int=int,
             _bytes=bytes, _isinst=isinstance, _PE=PermissionError, _fspath=os.fspath,
             _len=len, _type=type, _ptypes=path_types, _pmods=protected_modules,
             _getattr=getattr, _install=install):
        try:
            if event == "object.__setattr__" or event == "object.__delattr__":
                obj = args[0] if args else None
                if _isinst(obj, _type):
                    mod = _getattr(obj, "__module__", "") or ""
                    if _isinst(mod, _str) and mod.split(".")[0] in _pmods:
                        raise _PE("sandbox: changing " + mod + " classes is blocked")
                return
            if event == "open":
                path = args[0] if args else None
                if path is None or _isinst(path, _int):
                    return
                mode = args[1] if _len(args) > 1 else None
                flags = args[2] if _len(args) > 2 else 0
                writing = ((_isinst(mode, _str) and ("w" in mode or "a" in mode or "x" in mode
                                                     or "+" in mode))
                           or (_isinst(flags, _int) and flags & _wflags))
                p = _norm(path)
                if writing and not _inside(p, _write):
                    raise _PE("sandbox: writing outside the sandbox folder is blocked: " + p)
                if not writing and not _inside(p, _read):
                    raise _PE("sandbox: reading files outside the sandbox folder is blocked: " + p)
            elif event in _wev:
                for a in args:
                    if _isinst(a, (_str, _bytes)) or _type(a) in _ptypes:
                        p = _norm(a)
                        if not _inside(p, _write):
                            raise _PE("sandbox: changing files outside the sandbox folder is blocked: " + p)
                    elif a is not None and not _isinst(a, _int):
                        raise _PE("sandbox: only plain str, bytes or pathlib paths are allowed here")
            elif event in _lev:
                a = args[0] if args else None
                if a is None or _isinst(a, _int):
                    return
                if _isinst(a, _str) and a == ":memory:":
                    return
                if _isinst(a, (_str, _bytes)) or _type(a) in _ptypes:
                    s = a if _isinst(a, (_str, _bytes)) else _fspath(a)
                    if _isinst(s, _bytes):
                        s = s.decode("utf-8", "surrogateescape")
                    for ch in "*?[":
                        cut = s.find(ch)
                        if cut >= 0:
                            s = s[:cut] or "."
                    p = _norm(s)
                    allowed = _write if event in ("os.chdir", "sqlite3.connect") else _read
                    if not _inside(p, allowed):
                        raise _PE("sandbox: access outside the sandbox folder is blocked: " + p)
                else:
                    raise _PE("sandbox: only plain str, bytes or pathlib paths are allowed here")
            elif event == "import":
                mod = args[0] if args else ""
                if _isinst(mod, _str) and (mod in _deny or mod.split(".")[0] in _deny):
                    raise _PE("sandbox: importing " + mod + " is blocked")
                # A native extension (.pyd/.so) runs machine code no audit hook can watch:
                # only those shipped with the Python installation may load.
                lib = args[1] if _len(args) > 1 else None
                if _isinst(lib, _str) and lib and not _inside(_norm(lib), _install):
                    raise _PE("sandbox: loading native code from outside the Python "
                              "installation is blocked: " + mod)
            elif event.startswith("socket."):
                if not _net:
                    raise _PE("sandbox: network access is blocked")
            elif event in _blk or event.startswith(_bpre):
                raise _PE("sandbox: " + event + " is blocked")
        except _PE:
            raise
        except Exception:
            raise _PE("sandbox: could not check " + event + "; refused")

    with open(script, encoding="utf-8") as f:
        code = compile(f.read(), script, "exec")
    sys.argv = [script]
    sys.addaudithook(hook)
    return code

import sys as _s
_c = _install(_s.argv[1], _s.argv[2], _s.argv[3])
del _install
try:
    exec(_c, {"__name__": "__main__", "__file__": _s.argv[0], "__builtins__": __builtins__})
except SystemExit:
    raise
except BaseException as _e:
    import traceback as _tb
    _tb.print_exception(type(_e), _e, _e.__traceback__.tb_next)
    raise SystemExit(1)
'''


# --- layer 1 on Windows: a Job Object around the child ------------------------------------
_CREATE_SUSPENDED = 0x00000004
_CREATE_NO_WINDOW = 0x08000000
_JOB_LIMIT_ACTIVE_PROCESS = 0x00000008
_JOB_LIMIT_JOB_MEMORY = 0x00000200
_JOB_LIMIT_DIE_ON_UNHANDLED_EXCEPTION = 0x00000400
_JOB_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
_JOB_EXTENDED_LIMIT_INFORMATION = 9
_win = None


def _win_api():
    """kernel32/ntdll entry points for the Job Object, loaded once (Windows only)."""
    global _win
    if _win is None:
        import ctypes
        from ctypes import wintypes

        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [(n, ctypes.c_ulonglong) for n in (
                "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

        class BASIC(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong),
                        ("PerJobUserTimeLimit", ctypes.c_longlong),
                        ("LimitFlags", wintypes.DWORD),
                        ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t),
                        ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t),
                        ("PriorityClass", wintypes.DWORD),
                        ("SchedulingClass", wintypes.DWORD)]

        class EXTENDED(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", BASIC), ("IoInfo", IO_COUNTERS),
                        ("ProcessMemoryLimit", ctypes.c_size_t),
                        ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t),
                        ("PeakJobMemoryUsed", ctypes.c_size_t)]

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int,
                                                ctypes.c_void_p, wintypes.DWORD]
        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        k32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        ntdll = ctypes.WinDLL("ntdll")
        ntdll.NtResumeProcess.argtypes = [wintypes.HANDLE]
        _win = {"ctypes": ctypes, "k32": k32, "ntdll": ntdll, "EXTENDED": EXTENDED}
    return _win


class _Job:
    """A Windows Job Object holding one suspended child: one process at most, a memory
    cap, and everything killed when the job is closed."""

    def __init__(self, proc: subprocess.Popen, mem_mb: int):
        api = _win_api()
        ctypes, k32 = api["ctypes"], api["k32"]
        self.k32 = k32
        self.handle = k32.CreateJobObjectW(None, None)
        if not self.handle:
            raise OSError(ctypes.get_last_error(), "CreateJobObject failed")
        info = api["EXTENDED"]()
        info.BasicLimitInformation.LimitFlags = (
            _JOB_LIMIT_ACTIVE_PROCESS | _JOB_LIMIT_JOB_MEMORY
            | _JOB_LIMIT_DIE_ON_UNHANDLED_EXCEPTION | _JOB_LIMIT_KILL_ON_JOB_CLOSE)
        info.BasicLimitInformation.ActiveProcessLimit = 1
        info.JobMemoryLimit = max(64, int(mem_mb)) * 1024 * 1024
        try:
            if not k32.SetInformationJobObject(self.handle, _JOB_EXTENDED_LIMIT_INFORMATION,
                                               ctypes.byref(info), ctypes.sizeof(info)):
                raise OSError(ctypes.get_last_error(), "SetInformationJobObject failed")
            if not k32.AssignProcessToJobObject(self.handle, int(proc._handle)):
                raise OSError(ctypes.get_last_error(), "AssignProcessToJobObject failed")
        except Exception:
            self.close()
            raise

    def terminate(self):
        if self.handle:
            self.k32.TerminateJobObject(self.handle, 1)

    def close(self):
        if self.handle:
            self.k32.CloseHandle(self.handle)      # KILL_ON_JOB_CLOSE: nothing outlives this
            self.handle = None


def _resume(proc: subprocess.Popen) -> bool:
    """Resume a child created with CREATE_SUSPENDED (Popen closes the thread handle, so
    the whole process is resumed)."""
    return _win_api()["ntdll"].NtResumeProcess(int(proc._handle)) == 0


def _kill_tree(proc: subprocess.Popen, job) -> None:
    if job is not None:
        job.terminate()
    elif os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                       capture_output=True, check=False)
    else:  # pragma: no cover - POSIX only
        import signal
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            pass
    try:
        proc.kill()
    except Exception:
        pass


def run_python(code: str, timeout: float = DEFAULT_TIMEOUT,
               max_output: int = DEFAULT_MAX_OUTPUT, mem_mb: int = DEFAULT_MEM_MB,
               workdir: str | None = None, allow_network: bool | None = None) -> str:
    """Run ``code`` in a bounded child process and return its combined output.

    See the module docstring for what bounds it. stdout and stderr are merged and truncated
    to ``max_output`` chars. On timeout the whole process tree is killed and a clear message
    is returned with any partial output.
    """
    if not isinstance(code, str) or not code.strip():
        return "error: no code provided"

    jail = os.path.abspath(workdir) if workdir else sandbox_dir()
    os.makedirs(jail, exist_ok=True)
    net = ALLOW_NETWORK if allow_network is None else bool(allow_network)

    # Write the code to a temp file *inside the jail* so tracebacks have a path
    # and nothing is placed outside the sandbox.
    fd, script = tempfile.mkstemp(suffix=".py", prefix="snippet_", dir=jail)
    job = None
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(code)
        cmd = [sys.executable, "-I", "-B", "-X", "utf8", "-c", _GUARD, script, jail,
               "1" if net else "0"]
        kw = dict(cwd=jail, env=_child_env(jail), stdin=subprocess.DEVNULL,
                  stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if os.name == "nt":
            kw["creationflags"] = _CREATE_SUSPENDED | _CREATE_NO_WINDOW
        else:  # pragma: no cover - POSIX only
            kw["preexec_fn"] = _posix_limits(mem_mb, timeout)
            kw["start_new_session"] = True
        try:
            proc = subprocess.Popen(cmd, **kw)
        except Exception as e:  # pragma: no cover - launch failures are rare
            return f"error: {type(e).__name__}: {e}"

        if os.name == "nt":
            try:
                job = _Job(proc, mem_mb)
            except Exception as e:
                _log.warning("sandbox: no Job Object for the child (%s); running with the "
                             "in-process guard and a tree-kill timeout only", e)
                job = None
            try:
                if not _resume(proc):
                    raise OSError("NtResumeProcess failed")
            except Exception as e:
                _kill_tree(proc, job)
                proc.communicate()
                return f"error: could not start the sandboxed process ({e})"

        try:
            out, err = proc.communicate(timeout=timeout)
            timed_out = False
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_tree(proc, job)
            try:
                out, err = proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:  # pragma: no cover - pipes held open
                out, err = b"", b""

        out = (out or b"").decode("utf-8", "replace")
        err = (err or b"").decode("utf-8", "replace").strip()
        if timed_out:
            msg = f"error: TimeoutError: execution exceeded {timeout:g}s and was killed"
            partial = (out + ("\n" + err if err else "")).strip()
            return f"{msg}\n{_truncate(partial, max_output)}" if partial else msg

        combined = out
        if err:
            combined += ("\n" if combined and not combined.endswith("\n") else "") + err
        if proc.returncode != 0 and "error" not in combined.lower():
            combined += f"\n[exited with code {proc.returncode}]"
        combined = combined.strip()
        return _truncate(combined, max_output) if combined else "(no output)"
    finally:
        if job is not None:
            job.close()
        try:
            os.remove(script)
        except OSError:
            pass


# --- jailed file tools (replace the husk's unguarded read_file/write_file) -----

def _resolve_in_jail(path: str) -> str:
    """Resolve ``path`` against the jail and refuse anything that escapes it."""
    jail = sandbox_dir()
    full = os.path.abspath(os.path.join(jail, path))
    if os.path.commonpath([full, jail]) != jail:
        raise ValueError(f"path escapes the sandbox jail: {path!r}")
    return full


def read_file(path: str, max_chars: int = 20000) -> str:
    """Read a text file from inside the sandbox jail (paths are jail-relative)."""
    try:
        full = _resolve_in_jail(path)
    except ValueError as e:
        return f"error: {e}"
    if not os.path.exists(full):
        return f"error: FileNotFoundError: {path}"
    try:
        with open(full, encoding="utf-8", errors="replace") as f:
            return f.read()[:max_chars]
    except Exception as e:
        return f"error: {type(e).__name__}: {e}"


def write_file(path: str, content: str) -> str:
    """Write a text file inside the sandbox jail (paths are jail-relative)."""
    try:
        full = _resolve_in_jail(path)
    except ValueError as e:
        return f"error: {e}"
    try:
        os.makedirs(os.path.dirname(full) or ".", exist_ok=True)
        with open(full, "w", encoding="utf-8") as f:
            f.write(content)
        return f"wrote {len(content)} chars -> {path}"
    except Exception as e:
        return f"error: {type(e).__name__}: {e}"
