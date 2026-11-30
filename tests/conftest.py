"""Test logs go to a temp directory, so they do not mix with the real logs/app.log from the web page."""

import os
import tempfile

os.environ.setdefault("LOG_DIR", tempfile.mkdtemp(prefix="pra_test_logs_"))
