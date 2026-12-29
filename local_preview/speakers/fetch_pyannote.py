"""Download the pyannote community-1 pipeline once, for offline use.

    python -m local_preview.speakers.fetch_pyannote --out data/models/speakers/pyannote

First accept the conditions at https://huggingface.co/pyannote/speaker-diarization-community-1.
The access token is typed at a hidden prompt, used for this download and not saved.
"""

import argparse
import os
import sys
from getpass import getpass
from pathlib import Path

REPO = "pyannote/speaker-diarization-community-1"


def main(argv=None, ask=getpass):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

    token = ask("Paste your Hugging Face token (nothing will show), then press Return: ").strip()
    if not token:
        sys.exit("No token entered. Nothing was downloaded.")
    folder = Path(args.out) / REPO.split("/")[1]
    try:
        snapshot_download(REPO, local_dir=folder, token=token)
    except GatedRepoError:
        sys.exit(f"Not allowed yet. Accept the conditions at https://huggingface.co/{REPO}, check the token, then retry.")
    except HfHubHTTPError as exc:
        status = getattr(getattr(exc, "response", None), "status_code", "unknown")
        sys.exit(f"Hugging Face refused the download (status {status}). Check the token, then retry.")
    print(f"Done. Saved to {folder}. The token was not saved.")


if __name__ == "__main__":
    main()
