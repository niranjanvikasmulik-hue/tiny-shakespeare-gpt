"""Download the original Tiny Shakespeare text if it is missing."""

from pathlib import Path
from urllib.request import urlopen

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DESTINATION = Path(__file__).resolve().parent.parent / "data" / "tiny_shakespeare.txt"


def main():
    if DESTINATION.exists():
        print(f"Already present: {DESTINATION}")
        return
    with urlopen(URL, timeout=60) as response:
        data = response.read()
    if len(data) < 1_000_000:
        raise ValueError("Unexpectedly small download")
    data.decode("utf-8")
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    DESTINATION.write_bytes(data)
    print(f"Downloaded {len(data):,} bytes to {DESTINATION}")


if __name__ == "__main__":
    main()
