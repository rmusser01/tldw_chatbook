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
    "baseline": (Path(os.environ["FIRSTSEND_SOURCE"]), "41f8b6a4d1b59f638f6fe474f4c897420fefdfd8"),
    "candidate": (Path(os.environ["FIRSTSEND_SOURCE"]), "41f8b6a4d1b59f638f6fe474f4c897420fefdfd8"),
}
module.__file__ = __file__
original_app = module.app

def checked_app(profile, role, *, check_only=False):
    result = original_app(profile, role, check_only=True)
    guard = module.load("complete_config_guard", "postsave-current31-config-guard-r4.py", "e6dd4feafa440baa05e9dde3033121c443ebd9b2a6b46f64e5b918eb192968f6")
    guard.require_checked(profile)
    if check_only:
        return result
    observer_class = module.load("postsave_observer", "postsave-observer.py", "1399a479c2c5e0dadc6ac7a68d3ab6bc8fe9b3a13e4abdedae237b8a5601d592").Observer
    observer = observer_class(module.ROOTS[role][0], profile / "postsave-spans.json")
    observer.start()
    try:
        return original_app(profile, role)
    finally:
        observer.close()

module.app = checked_app
if __name__ == "__main__":
    module.main()
