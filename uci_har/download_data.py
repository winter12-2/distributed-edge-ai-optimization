import io
import urllib.request
import zipfile
from pathlib import Path

URL = ("https://archive.ics.uci.edu/static/public/240/"
       "human+activity+recognition+using+smartphones.zip")
DATA = Path(__file__).resolve().parent / "data"


def main():
    target = DATA / "UCI HAR Dataset" / "train" / "y_train.txt"
    if target.exists():
        print(f"Already present: {target.parent.parent}")
        return
    DATA.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {URL} ...")
    blob = urllib.request.urlopen(URL, timeout=120).read()
    outer = zipfile.ZipFile(io.BytesIO(blob))
    # the uci zip has another zip inside it, so unzip that one if its there
    inner_names = [n for n in outer.namelist() if n.endswith("UCI HAR Dataset.zip")]
    if inner_names:
        inner = zipfile.ZipFile(io.BytesIO(outer.read(inner_names[0])))
        inner.extractall(DATA)
    else:
        outer.extractall(DATA)
    assert target.exists(), f"Unzipped, but {target} is missing - check {DATA}"
    print(f"Done: {target.parent.parent}")


if __name__ == "__main__":
    main()