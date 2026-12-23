"""Download the pinned Linux wheel for manual upload to Kaggle Input."""

import hashlib
import json
import urllib.request
import zipfile
from email.parser import BytesParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def verify(path, spec):
    if path.stat().st_size != spec["size"]:
        raise ValueError("wheel size differs")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != spec["sha256"]:
            raise ValueError("wheel SHA256 differs")
    with zipfile.ZipFile(path) as z:
        if z.testzip() is not None:
            raise ValueError("wheel ZIP CRC failed")
        metadata = BytesParser().parsebytes(
            z.read(f"bitsandbytes-{spec['version']}.dist-info/METADATA")
        )
        if metadata["Name"] != spec["name"] or metadata["Version"] != spec["version"]:
            raise ValueError("wheel package identity differs")
        return {
            "requires_python": metadata["Requires-Python"],
            "requires_dist": metadata.get_all("Requires-Dist", []),
            "cuda_libraries": [n for n in z.namelist() if "libbitsandbytes_cuda" in n],
        }


def main():
    spec = json.loads((ROOT / "config/kaggle_bitsandbytes_wheel.json").read_text())
    out = ROOT / ".tools/kaggle-offline-wheels"
    out.mkdir(parents=True, exist_ok=True)
    wheel = out / spec["filename"]
    if not wheel.exists():
        partial = wheel.with_suffix(".whl.partial")
        if partial.exists():
            raise FileExistsError("previous partial download retained: " + str(partial))
        print("Downloading", spec["url"], flush=True)
        with (
            urllib.request.urlopen(spec["url"], timeout=60) as response,
            partial.open("xb") as f,
        ):
            while block := response.read(1024 * 1024):
                f.write(block)
        verify(partial, spec)
        partial.replace(wheel)
    proof = {"status": "verified", **spec, **verify(wheel, spec), "gpu_tested": False}
    (out / "wheel-manifest.json").write_text(json.dumps(proof, indent=2) + "\n")
    print(json.dumps({"file": str(wheel), **proof}, indent=2), flush=True)


if __name__ == "__main__":
    main()
