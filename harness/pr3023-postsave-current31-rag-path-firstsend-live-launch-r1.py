"""Rebind the reviewed disposable live launcher to the exact merged source."""
import hashlib
import importlib.util
import os
from pathlib import Path

original = Path(__file__).with_name("pr3023-current-live-launch-r2.py")
assert hashlib.sha256(original.read_bytes()).hexdigest() == "b30cc93e757927ec33151ec0cefcc81e36a8ddef5ef287fec8f0dd87d2327b94"
spec = importlib.util.spec_from_file_location("merged_live_launcher", original)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module.ROOTS = {
    "baseline": (Path(os.environ["FIRSTSEND_SOURCE"]), "b617cbaffde888a8b613d6a189b563cb96803808"),
    "candidate": (Path(os.environ["FIRSTSEND_SOURCE"]), "a556403cd447f4c1e471b567f8acb4a7aa232213"),
}
module.__file__ = __file__
original_app = module.app

def checked_app(profile, role, *, check_only=False):
    result = original_app(profile, role, check_only=True)
    guard = module.load("complete_config_guard", "postsave-current31-config-guard-r4.py", "f6fcd3b34cb9eeaf6da0a58e56b3178bfd10600e8a46f5af8ffbc32efdc63221")
    guard.require_checked(profile)
    if check_only:
        return result
    return original_app(profile, role)

module.app = checked_app
if __name__ == "__main__":
    module.main()
