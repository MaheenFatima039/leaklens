"""Load a notebook or dataset from a public link (GitHub, GitHub Gist or Kaggle).

Only these hosts are allowed, downloads are size-limited, and only https is used,
so the hosted app cannot be pointed at arbitrary internal addresses.
"""

from __future__ import annotations

import io
import os
import re
import zipfile
from urllib.parse import unquote, urlparse

import requests

ALLOWED_HOSTS = {"github.com", "raw.githubusercontent.com", "gist.github.com", "gist.githubusercontent.com",
                 "kaggle.com", "www.kaggle.com"}
REDIRECT_HOSTS = ALLOWED_HOSTS | {"storage.googleapis.com", "objects.githubusercontent.com"}
MAX_BYTES = 60 * 1024 * 1024
DATA_EXT = (".csv", ".xlsx", ".xls", ".parquet", ".json")


class FetchError(ValueError):
    """A link could not be loaded; the message is safe to show to the user."""


def _kaggle_auth(username: str | None, key: str | None):
    username = username or os.environ.get("KAGGLE_USERNAME", "")
    key = key or os.environ.get("KAGGLE_KEY", "")
    if not (username and key):
        try:
            import streamlit as st
            username = username or st.secrets.get("KAGGLE_USERNAME", "")
            key = key or st.secrets.get("KAGGLE_KEY", "")
        except Exception:
            pass
    if not (username and key):
        raise FetchError("Kaggle needs an API key to download. Add your Kaggle username and key in AI settings "
                         "(Kaggle > Settings > Create New Token), or download the file and upload it instead.")
    return (username, key)


def _get(url: str, auth=None) -> requests.Response:
    try:
        r = requests.get(url, auth=auth, timeout=30, stream=True, headers={"User-Agent": "LeakLens"})
    except requests.RequestException as exc:
        raise FetchError(f"Could not reach the link: {exc.__class__.__name__}.") from exc
    if urlparse(r.url).hostname not in REDIRECT_HOSTS:
        raise FetchError("The link redirected to a site LeakLens does not download from.")
    if r.status_code == 404:
        raise FetchError("Nothing was found at that link. Check that it is public and spelled correctly.")
    if r.status_code in (401, 403):
        raise FetchError("Access was refused. The file may be private, or the Kaggle key is wrong.")
    if r.status_code >= 400:
        raise FetchError(f"The site answered with error {r.status_code}.")
    return r


def _read(r: requests.Response) -> bytes:
    buf = io.BytesIO()
    for chunk in r.iter_content(1 << 16):
        buf.write(chunk)
        if buf.tell() > MAX_BYTES:
            raise FetchError("The file is larger than 60 MB. Download it and upload a smaller copy.")
    return buf.getvalue()


def _name_from(path: str, default: str) -> str:
    name = unquote(path.rstrip("/").split("/")[-1]) or default
    return re.sub(r"[^\w.\- ]", "_", name)[:120]


def fetch(url: str, kind: str, kaggle_user: str | None = None, kaggle_key: str | None = None) -> tuple[str, bytes]:
    """Return (filename, bytes). kind is 'notebook' or 'dataset'."""
    url = url.strip()
    p = urlparse(url if "://" in url else "https://" + url)
    host = (p.hostname or "").lower()
    if p.scheme not in ("https", "http") or host not in ALLOWED_HOSTS:
        raise FetchError("Paste a link from github.com, gist.github.com or kaggle.com.")
    parts = [x for x in p.path.split("/") if x]

    # ---- GitHub ----------------------------------------------------------
    if host == "github.com":
        if len(parts) >= 5 and parts[2] in ("blob", "raw"):
            raw = f"https://raw.githubusercontent.com/{parts[0]}/{parts[1]}/{'/'.join(parts[3:])}"
            return _name_from(p.path, kind), _read(_get(raw))
        raise FetchError("Open the file on GitHub and copy its link (it contains /blob/), not the repository page.")
    if host == "raw.githubusercontent.com" or host == "gist.githubusercontent.com":
        return _name_from(p.path, kind), _read(_get(f"https://{host}{p.path}"))
    if host == "gist.github.com":
        if len(parts) >= 2:
            raw = f"https://gist.githubusercontent.com/{parts[0]}/{parts[1]}/raw"
            r = _get(raw)
            name = "gist_notebook.ipynb" if kind == "notebook" else "gist_data.csv"
            return name, _read(r)
        raise FetchError("That does not look like a gist link.")

    # ---- Kaggle ------------------------------------------------------------
    auth = _kaggle_auth(kaggle_user, kaggle_key)
    if kind == "notebook":
        if len(parts) >= 3 and parts[0] in ("code", "kernels"):
            user, slug = parts[1], parts[2]
            r = _get(f"https://www.kaggle.com/api/v1/kernels/pull?userName={user}&kernelSlug={slug}", auth=auth)
            try:
                blob = r.json()["blob"]
            except (ValueError, KeyError) as exc:
                raise FetchError("Kaggle did not return the notebook.") from exc
            ext = ".ipynb" if str(blob.get("kernelType", "notebook")).lower() == "notebook" else ".py"
            return f"{slug}{ext}", str(blob.get("source", "")).encode("utf-8")
        raise FetchError("Use a Kaggle notebook link like kaggle.com/code/<user>/<notebook>.")
    if len(parts) >= 3 and parts[0] == "datasets":
        owner, slug = parts[1], parts[2]
        data = _read(_get(f"https://www.kaggle.com/api/v1/datasets/download/{owner}/{slug}", auth=auth))
        if data[:2] == b"PK":
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                files = [n for n in z.namelist() if n.lower().endswith(DATA_EXT)]
                if not files:
                    raise FetchError("The Kaggle dataset has no CSV, Excel, Parquet or JSON file.")
                biggest = max(files, key=lambda n: z.getinfo(n).file_size)
                if z.getinfo(biggest).file_size > MAX_BYTES:
                    raise FetchError("The dataset file is larger than 60 MB.")
                return _name_from(biggest, "dataset.csv"), z.read(biggest)
        return f"{slug}.csv", data
    raise FetchError("Use a Kaggle dataset link like kaggle.com/datasets/<owner>/<dataset>.")
