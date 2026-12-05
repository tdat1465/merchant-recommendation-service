from pathlib import Path
import io
import zipfile
import hashlib
import requests

URL = "https://raw.githubusercontent.com/turnoworks/MLA_METROPOLIS/main/foursquare_data.zip"
CSV = Path("data/nyc.csv")
SHA256 = "60a235386a5324f55c9f24fb1b06e55a38a0d53c0242435d754b38c0cc0b514a"


def fetch():
    if not CSV.exists():
        response = requests.get(URL, timeout=180)
        response.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            data = archive.read("foursquare_data/dataset_TSMC2014_NYC.csv")
        if hashlib.sha256(data).hexdigest() != SHA256:
            raise ValueError("Unexpected dataset revision")
        CSV.parent.mkdir(exist_ok=True)
        CSV.write_bytes(data)
    if hashlib.sha256(CSV.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Local CSV checksum mismatch")


if __name__ == "__main__":
    fetch()
