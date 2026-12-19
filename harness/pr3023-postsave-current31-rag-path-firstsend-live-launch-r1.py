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
    "baseline": (Path(os.environ["FIRSTSEND_SOURCE"]), "cbc002f5216a66885acec8f69dfd6a89c9298523"),
    "candidate": (Path(os.environ["FIRSTSEND_SOURCE"]), "695a8b8fddf459c686fb5322a0cdc9e28c9d74ac"),
}
module.__file__ = __file__
original_app = module.app

def checked_app(profile, role, *, check_only=False):
    result = original_app(profile, role, check_only=True)
    guard = module.load("complete_config_guard", "postsave-current31-config-guard-r4.py", "a1f97f118e0117cbdb837c5626062dc05690c15ecb1c3302684b06414208ede7")
    guard.require_checked(profile)
    if check_only:
        return result
    return original_app(profile, role)

module.app = checked_app
if __name__ == "__main__":
    module.main()
