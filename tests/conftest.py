"""Point every test at a throwaway data folder, before the app is imported."""

from __future__ import annotations

import os
import tempfile

os.environ["LAIS_HOME"] = tempfile.mkdtemp(prefix="lais-test-")
for name in ("LAIS_MODELS_DIR", "LAIS_OUTPUTS_DIR", "LAIS_UPLOADS_DIR", "LAIS_ALLOW_EXTERNAL_PATHS"):
    os.environ.pop(name, None)
