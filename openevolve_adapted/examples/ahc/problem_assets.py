"""Read and verify the bundled AHC058 resources used by the experiment."""

import hashlib
from pathlib import Path


REFERENCE_REVISION = "6c40e82dab9d5de7416ac873ad5cd3106084aaed"
PROMPT_SHA256 = "7afdf3d5d298953acebe0463962d23ee9d528386423b62af20c5b2ff998d729d"
PROBLEM_TREE_SHA256 = "0ceb03848cf3ec69c284d971bde8ded6859fb79c5196e17b65289312e9350060"
PROMPT_FILE = Path(__file__).with_name("ahc058_prompt.txt")
PROBLEM_DIR = Path(__file__).parent / "lib" / "problems" / "ahc058"


def read_prompt() -> str:
    content = PROMPT_FILE.read_bytes()
    if hashlib.sha256(content).hexdigest() != PROMPT_SHA256:
        raise ValueError(f"AHC058 prompt differs from reference {REFERENCE_REVISION}: {PROMPT_FILE}")
    return content.decode("utf-8")


def problem_directory() -> Path:
    if not PROBLEM_DIR.is_dir():
        raise FileNotFoundError(f"Missing bundled AHC058 problem directory: {PROBLEM_DIR}")
    digest = hashlib.sha256()
    for file in sorted(PROBLEM_DIR.rglob("*")):
        if file.is_symlink():
            raise ValueError(f"Unexpected symbolic link in AHC058 problem assets: {file}")
        if file.is_file():
            digest.update(file.relative_to(PROBLEM_DIR).as_posix().encode() + b"\0")
            digest.update(hashlib.sha256(file.read_bytes()).digest())
    if digest.hexdigest() != PROBLEM_TREE_SHA256:
        raise ValueError(f"AHC058 problem tree differs from reference {REFERENCE_REVISION}: {PROBLEM_DIR}")
    return PROBLEM_DIR
