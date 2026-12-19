"""Run Isaac Sim work in a forked child so a Modal function can return normally.

Isaac Sim's shutdown can hang, so scripts end with os._exit. Called directly in a Modal function,
os._exit makes Modal lose the input and retry it (up to 8 times). The child exits hard; the parent
waits and returns.
"""

import os
import sys


def run_forked(fn, *args, **kwargs) -> None:
  pid = os.fork()
  if pid == 0:
    code = 0
    try:
      fn(*args, **kwargs)
    except BaseException:
      import traceback

      traceback.print_exc()
      code = 1
    finally:
      sys.stdout.flush()
      sys.stderr.flush()
      os._exit(code)
  _, status = os.waitpid(pid, 0)
  if os.waitstatus_to_exitcode(status) != 0:
    raise RuntimeError(f"forked Isaac Sim run failed with exit status {os.waitstatus_to_exitcode(status)}")
