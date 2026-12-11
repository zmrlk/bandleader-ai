"""Open-source repository hygiene tests (enforced in CI).

Guards against common public-release mistakes:
  1. Hardcoded personal filesystem paths (/Users/..., /home/...).
  2. Forbidden or copyleft/unapproved audio imports (soxr, pedalboard, fluidsynth, etc.).
  3. Missing Apache-2.0 / OpenSSF governance files.
  4. Accidentally committed binary media or model weight files.
"""

from __future__ import annotations

import ast
import pathlib
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]

FORBIDDEN_IMPORTS = {
    "soxr",
    "pedalboard",
    "fluidsynth",
    "librosa",
    "demucs",
    "audio_separator",
    "spleeter",
    "crepe",
    "espeak",
}

FORBIDDEN_BINARY_EXTENSIONS = {
    ".mp3",
    ".wav",
    ".flac",
    ".m4a",
    ".ogg",
    ".mp4",
    ".sf2",
    ".onnx",
    ".ckpt",
    ".pt",
    ".pth",
    ".safetensors",
}

REQUIRED_GOVERNANCE_FILES = (
    "LICENSE",
    "NOTICE",
    "README.md",
    "ARCHITECTURE.md",
    "SECURITY.md",
    "CONTRIBUTING.md",
    "CHANGELOG.md",
    "pyproject.toml",
    ".gitignore",
    ".github/workflows/ci.yml",
)


class TestOSSHygiene(unittest.TestCase):
    def test_required_governance_files_present(self) -> None:
        missing = [rel for rel in REQUIRED_GOVERNANCE_FILES if not (REPO_ROOT / rel).is_file()]
        self.assertEqual(missing, [], f"Missing required OSS governance files: {missing}")

        license_text = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
        self.assertIn("Apache License", license_text)
        self.assertIn("Version 2.0, January 2004", license_text)

    def test_no_forbidden_imports_in_python_sources(self) -> None:
        violations: list[str] = []
        for folder in ("src", "tests", "examples"):
            base = REPO_ROOT / folder
            if not base.exists():
                continue
            for py_file in sorted(base.rglob("*.py")):
                tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            top = alias.name.split(".")[0]
                            if top in FORBIDDEN_IMPORTS:
                                violations.append(f"{py_file.relative_to(REPO_ROOT)}:{node.lineno} imports {top}")
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        top = node.module.split(".")[0]
                        if top in FORBIDDEN_IMPORTS:
                            violations.append(f"{py_file.relative_to(REPO_ROOT)}:{node.lineno} imports {top}")
        self.assertEqual(violations, [], f"Forbidden imports detected: {violations}")

    def test_no_hardcoded_personal_paths(self) -> None:
        hits: list[str] = []
        scan_roots = [
            REPO_ROOT / "src",
            REPO_ROOT / "tests",
            REPO_ROOT / "examples",
            REPO_ROOT / "README.md",
            REPO_ROOT / "ARCHITECTURE.md",
            REPO_ROOT / "NOTICE",
        ]
        this_file = pathlib.Path(__file__).resolve()
        for target in scan_roots:
            paths = [target] if target.is_file() else sorted(target.rglob("*"))
            for p in paths:
                if not p.is_file() or p.resolve() == this_file:
                    continue
                if p.suffix not in {".py", ".md", ".json", ".toml", ".yml", ".yaml", ""}:
                    continue
                text = p.read_text(encoding="utf-8", errors="ignore")
                for marker in ("/Users/", "/home/", "C:\\Users\\"):
                    if marker in text:
                        hits.append(f"{p.relative_to(REPO_ROOT)} contains {marker}")
        self.assertEqual(hits, [], f"Personal paths detected: {hits}")

    def test_no_committed_audio_or_weight_binaries(self) -> None:
        binaries: list[str] = []
        for p in sorted(REPO_ROOT.rglob("*")):
            if any(part.startswith(".") and part != ".github" for part in p.relative_to(REPO_ROOT).parts):
                continue
            if p.is_file() and p.suffix.lower() in FORBIDDEN_BINARY_EXTENSIONS:
                binaries.append(str(p.relative_to(REPO_ROOT)))
        self.assertEqual(binaries, [], f"Binary audio/model files must not live in repo: {binaries}")


if __name__ == "__main__":
    unittest.main()
