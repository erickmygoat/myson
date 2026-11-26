"""Regression tests for the sandboxed ``run_python`` (guard + Windows Job Object).

Run from the repo root:
    python -m unittest myson.tools.test_sandbox -v

Each test runs a real child interpreter against a throwaway jail under the system temp
folder. No network is touched and no model is loaded.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import textwrap
import time
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

ON_WINDOWS = os.name == "nt"


class SandboxTestBase(unittest.TestCase):
    def setUp(self):
        self.base = tempfile.mkdtemp(prefix="myson_sbx_test_")
        self.jail = os.path.join(self.base, "jail")
        self.outside = os.path.join(self.base, "outside")
        os.makedirs(self.jail)
        os.makedirs(self.outside)
        self._old_env = os.environ.get("MYSON_SANDBOX_DIR")
        os.environ["MYSON_SANDBOX_DIR"] = self.jail
        from myson.tools import sandbox
        self.sandbox = sandbox

    def tearDown(self):
        if self._old_env is None:
            os.environ.pop("MYSON_SANDBOX_DIR", None)
        else:
            os.environ["MYSON_SANDBOX_DIR"] = self._old_env
        shutil.rmtree(self.base, ignore_errors=True)

    def run_code(self, code, **kw):
        kw.setdefault("timeout", 20)
        # Windows text-mode stdout yields CRLF; compare on LF.
        out = self.sandbox.run_python(textwrap.dedent(code), **kw)
        return out.replace(chr(13) + chr(10), chr(10))

    def assertRefused(self, out, msg=""):
        self.assertIn("PermissionError", out, msg or out)


class TestOrdinaryCode(SandboxTestBase):
    def test_stdlib_modules_work(self):
        out = self.run_code("""
            import json, fractions
            from fractions import Fraction
            print(json.dumps({"a": [1, 2, 3]}), Fraction(1, 3) + Fraction(1, 6))
        """)
        self.assertEqual(out, '{"a": [1, 2, 3]} 1/2')

    def test_pathlib_file_ops_inside_jail(self):
        out = self.run_code("""
            import pathlib
            d = pathlib.Path("sub/deeper")
            d.mkdir(parents=True)
            f = d / "a.txt"
            f.write_text("hello")
            g = d / "b.txt"
            f.rename(g)
            print(g.read_text(), f.exists(), g.exists())
            g.unlink()
            print(g.exists())
        """)
        self.assertEqual(out, "hello False True\nFalse")
        self.assertTrue(os.path.isdir(os.path.join(self.jail, "sub", "deeper")))

    def test_tempfile_works_inside_jail(self):
        out = self.run_code("""
            import tempfile, os
            with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as t:
                t.write("x")
                name = t.name
            print(os.path.exists(name))
            os.remove(name)
            with tempfile.TemporaryDirectory() as d:
                print(os.path.isdir(d))
        """)
        self.assertEqual(out, "True\nTrue")

    def test_sqlite_is_refused(self):
        # ATTACH DATABASE opens any path from inside SQLite's C code, where no audit hook
        # sees it, so the module is not available in the sandbox at all.
        out = self.run_code("""
            import sqlite3
        """)
        self.assertIn("PermissionError", out)
        self.assertIn("sqlite3", out)

    def test_native_extension_from_the_jail_is_refused(self):
        out = self.run_code("""
            import importlib.machinery, importlib.util
            open("evil.pyd", "wb").write(b"MZ" + b"\\0" * 64)
            spec = importlib.util.spec_from_file_location(
                "evil", "evil.pyd", loader=importlib.machinery.ExtensionFileLoader("evil", "evil.pyd"))
            importlib.util.module_from_spec(spec)
        """)
        self.assertIn("PermissionError", out)
        self.assertIn("native code", out)

    def test_unicode_output_round_trips(self):
        text = "café 25°C ✓ 日本"
        out = self.run_code("print('caf\\u00e9 25\\u00b0C \\u2713 \\u65e5\\u672c')")
        self.assertEqual(out, text)

    def test_unicode_in_source_and_stderr(self):
        text = "café 日本"
        out = self.run_code(
            "import sys\nsys.stderr.write('" + text + "')\nprint('" + text + "')")
        self.assertEqual(out.count(text), 2, out)

    def test_traceback_line_numbers_match_snippet(self):
        out = self.run_code("x = 1\ny = 2\n\nraise ValueError('boom')\n")
        self.assertIn("ValueError: boom", out)
        self.assertRegex(out, r"line 4, in <module>")
        # the guard wrapper must not leak into the traceback
        self.assertNotIn("_install", out)

    def test_traceback_shows_snippet_source_line(self):
        out = self.run_code("a = 1\nb = a / 0\n")
        self.assertIn("ZeroDivisionError", out)
        self.assertRegex(out, r"line 2")
        self.assertIn("b = a / 0", out)

    def test_empty_code_is_an_error(self):
        self.assertTrue(self.sandbox.run_python("   ").startswith("error"))

    def test_snippet_file_is_cleaned_up(self):
        self.run_code("print(1)")
        left = [n for n in os.listdir(self.jail) if n.startswith("snippet_")]
        self.assertEqual(left, [])


class TestRefusals(SandboxTestBase):
    def test_write_outside_jail_refused(self):
        target = os.path.join(self.outside, "evil.txt")
        out = self.run_code(f"open({target!r}, 'w').write('x')")
        self.assertRefused(out)
        self.assertFalse(os.path.exists(target))

    def test_append_and_create_outside_jail_refused(self):
        target = os.path.join(self.outside, "evil2.txt")
        out = self.run_code(f"open({target!r}, 'a').write('x')")
        self.assertRefused(out)
        out = self.run_code(f"import os\nos.open({target!r}, os.O_WRONLY | os.O_CREAT)")
        self.assertRefused(out)
        self.assertFalse(os.path.exists(target))

    def test_pathlib_write_outside_jail_refused(self):
        target = os.path.join(self.outside, "evil3.txt")
        out = self.run_code(f"import pathlib\npathlib.Path({target!r}).write_text('x')")
        self.assertRefused(out)
        self.assertFalse(os.path.exists(target))

    def test_read_outside_jail_refused(self):
        secret = os.path.join(self.outside, "secret.txt")
        with open(secret, "w", encoding="utf-8") as f:
            f.write("TOPSECRET")
        out = self.run_code(f"print(open({secret!r}).read())")
        self.assertRefused(out)
        self.assertNotIn("TOPSECRET", out)

    def test_listing_outside_jail_refused(self):
        with open(os.path.join(self.outside, "seen.txt"), "w") as f:
            f.write("x")
        out = self.run_code(f"import os\nprint(os.listdir({self.outside!r}))")
        self.assertRefused(out)
        self.assertNotIn("seen.txt", out)

    def test_scandir_and_glob_outside_jail_refused(self):
        out = self.run_code(f"import os\nlist(os.scandir({self.outside!r}))")
        self.assertRefused(out)
        out = self.run_code(
            f"import glob, os\nprint(glob.glob(os.path.join({self.outside!r}, '*')))")
        self.assertRefused(out)

    def test_chdir_out_refused(self):
        out = self.run_code(f"import os\nos.chdir({self.outside!r})")
        self.assertRefused(out)

    def test_rename_out_refused(self):
        dst = os.path.join(self.outside, "moved.txt")
        out = self.run_code(f"""
            import os
            open("inside.txt", "w").write("x")
            os.rename("inside.txt", {dst!r})
        """)
        self.assertRefused(out)
        self.assertFalse(os.path.exists(dst))
        self.assertTrue(os.path.exists(os.path.join(self.jail, "inside.txt")))

    def test_delete_outside_refused(self):
        victim = os.path.join(self.outside, "victim.txt")
        with open(victim, "w") as f:
            f.write("keep me")
        out = self.run_code(f"import os\nos.remove({victim!r})")
        self.assertRefused(out)
        self.assertTrue(os.path.exists(victim))

    def test_socket_refused(self):
        out = self.run_code("import socket\nsocket.socket()")
        self.assertRefused(out)

    def test_urllib_to_loopback_refused(self):
        out = self.run_code("""
            import urllib.request
            urllib.request.urlopen("http://127.0.0.1:9/", timeout=2)
        """)
        self.assertRefused(out)

    def test_subprocess_refused(self):
        out = self.run_code(
            "import subprocess\nprint(subprocess.run(['whoami'], capture_output=True))")
        self.assertRefused(out)

    def test_os_system_refused(self):
        out = self.run_code("import os\nos.system('echo hi > pwned.txt')")
        self.assertRefused(out)
        self.assertFalse(os.path.exists(os.path.join(self.jail, "pwned.txt")))

    @unittest.skipUnless(ON_WINDOWS, "_winapi is Windows-only")
    def test_winapi_createprocess_refused(self):
        out = self.run_code("""
            import _winapi
            _winapi.CreateProcess(None, "cmd /c echo hi", None, None, False, 0, None, None, None)
        """)
        self.assertRefused(out)

    def test_ctypes_import_refused(self):
        out = self.run_code("import ctypes")
        self.assertRefused(out)

    def test_gc_get_objects_refused(self):
        out = self.run_code("import gc\nprint(len(gc.get_objects()))")
        self.assertRefused(out)

    def test_settrace_refused(self):
        out = self.run_code("import sys\nsys.settrace(lambda *a: None)")
        self.assertRefused(out)

    def test_patched_pathlib_fspath_refused(self):
        secret = os.path.join(self.outside, "secret2.txt")
        with open(secret, "w", encoding="utf-8") as f:
            f.write("TOPSECRET2")
        out = self.run_code(f"""
            import pathlib
            target = {secret!r}
            pathlib.Path.__fspath__ = lambda self: target
            print(open(pathlib.Path("harmless.txt")).read())
        """)
        self.assertRefused(out)
        self.assertNotIn("TOPSECRET2", out)

    def test_patched_pathlib_cannot_write_outside(self):
        target = os.path.join(self.outside, "evil4.txt")
        out = self.run_code(f"""
            import pathlib
            target = {target!r}
            pathlib.PurePath.__fspath__ = lambda self: target
            pathlib.Path("harmless.txt").write_text("x")
        """)
        self.assertRefused(out)
        self.assertFalse(os.path.exists(target))


class TestLimits(SandboxTestBase):
    def test_timeout_kills_sleeping_snippet(self):
        t0 = time.monotonic()
        out = self.run_code("import time\ntime.sleep(30)", timeout=2)
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 6, f"took {elapsed:.1f}s")
        self.assertIn("TimeoutError", out)
        self.assertIn("exceeded 2s", out)

    @unittest.skipUnless(ON_WINDOWS, "the job-object memory cap is Windows-only here")
    def test_memory_cap_raises_memoryerror(self):
        out = self.run_code("""
            b = bytearray(900 * 1024 * 1024)
            print("allocated", len(b))
        """, mem_mb=256)
        self.assertIn("MemoryError", out)
        self.assertNotIn("allocated", out)

    def test_output_is_truncated(self):
        out = self.run_code("print('x' * 5000)", max_output=100)
        self.assertIn("truncated", out)
        self.assertLess(len(out), 200)


class TestNetworkOptIn(SandboxTestBase):
    def test_allow_network_lets_socket_be_created(self):
        # Only creates (and closes) a socket; nothing connects anywhere.
        out = self.run_code("""
            import socket
            s = socket.socket()
            print("created", s.family is not None)
            s.close()
        """, allow_network=True)
        self.assertEqual(out, "created True")

    def test_network_still_blocked_with_allow_false(self):
        out = self.run_code("import socket\nsocket.socket()", allow_network=False)
        self.assertRefused(out)


if __name__ == "__main__":
    unittest.main()
