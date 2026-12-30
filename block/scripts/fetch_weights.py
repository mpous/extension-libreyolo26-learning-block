"""Download the 18 LibreYOLO26 checkpoints (Apache-2.0) and check their SHA-256.

    python3 scripts/fetch_weights.py /app/weights            # used by the Dockerfile
    python3 scripts/fetch_weights.py weights/ n              # only the n checkpoints
    python3 scripts/fetch_weights.py weights/ LibreYOLO26m-cls

Every file is pinned to a commit of its Hugging Face repository (huggingface.co/LibreYOLO).
"""
import hashlib
import os
import sys
import urllib.request

URL = "https://huggingface.co/LibreYOLO/{stem}/resolve/{rev}/{stem}.pt"
# stem: (commit, SHA-256 of the .pt)
FILES = {
    "LibreYOLO26n": ("f6ad57553687c5cbfcdc41a43f2ff45774816916", "a522e29901d2fa6c80ef530dec8d301d37ffdcedd8f2262ef865f6e378ffe74c"),
    "LibreYOLO26n-seg": ("c504eff4305be9b75d1416d32e26fbab34e6f3e3", "24fa819b61448c5f662b395bbe45c8e187d3429caba8e4f25b7b2fede06fc9dd"),
    "LibreYOLO26n-pose": ("913c9d7e545e7b859de3f4bacc06fd738b93cf17", "dcce90baa3e52ad3f253fae0ea3eaf40251a78cb30ef9fd803fd1e29592fbba9"),
    "LibreYOLO26n-obb": ("894b89cb810a70ed39d82a6c2259d9a1d4427779", "3a56cbd9cd182da0df85a2aee85a7c678be324c5dce846c67abae04c90c96ab5"),
    "LibreYOLO26n-cls": ("be9a46ce9147f6852c5e9ccb1d745babcc631205", "b8f0e817321e6a21cc9d246ce4efc71a5a13778daf3720e132a5bc6bc4c23958"),
    "LibreYOLO26n-obj365": ("2cb935536a69aeb82bac5e78c31c687149c48d64", "9e2472c173a4b86d3347eba54c9c87bd34baef4bc3a93555094018383a67c5f5"),
    "LibreYOLO26s": ("1457a12306f7685184d8f9a0270efd595de1f7b7", "183c9d093c42d5725284bcf75d58907667f4683f7c7097f1aceab0921425b09d"),
    "LibreYOLO26s-seg": ("d6341bd430c5267758dcbd1cbe54de6fc27ff361", "fe2fc35cf5d89e64d8a9d5308e00a16c88f3449de5aace1947dc1c196db002b5"),
    "LibreYOLO26s-pose": ("debed6bad1433d124d05a87cc92eff78945e17a0", "5c91480edc0d518a2482263e9efdfe658e0c5f67950e9e88706f525ff074893d"),
    "LibreYOLO26s-obb": ("db219bd4e37f9724a369771056051555de4c5a12", "036827766fb4c5eb066b1de7414bc7089df37c35a9123c51de39300b96e9d735"),
    "LibreYOLO26s-cls": ("6bfb1006cce3f9e608bd2a7f2a2e4584d883249d", "6f05aab3270e023362ee713031e149cd67a7f2452393f54c0a1656d2f4d8475d"),
    "LibreYOLO26s-obj365": ("705cc4bfc7e1097a73c44c5166aec3f52ef5853f", "f1715a29c3c7e0352ae177a2680e7584239a88c8de515cc424bc194c45126f3b"),
    "LibreYOLO26m": ("0276ef451404304c75d20a5fbd571b5b4c9dbb16", "2f90603108f2a107098043fce4c2e9032c7547bb534378b99f745437fd05b843"),
    "LibreYOLO26m-seg": ("ec7536494e2ba6c50623b97331bbf9b7cc9f7782", "10d7dee3fd6fd5ad3d487dfccaf4ae428efd8b4e78da19fbd0a922d20e36033b"),
    "LibreYOLO26m-pose": ("7c264a6c719a161d006ed83076e0aaa57a87201e", "c3e1209327ad5ac4f9ff65f2e89f68d2a14ece85774dba0443f1e176d94f2e95"),
    "LibreYOLO26m-obb": ("76655f003dc77931695c51af83ab4034fc903319", "a6530bcb2267acf368454c24847a99f5843bf0c700aae22a65dc82ae7d2643e5"),
    "LibreYOLO26m-cls": ("35c1af9c9ba0138a63176230e72d10a27b802781", "65f99367c3786e41a847f86915a15d896891044e4f53468ad61fbe72b27bd54d"),
    "LibreYOLO26m-obj365": ("3161e2ef6e562837dd92077a4c67d94d38db0d6e", "261975f7846d5c7c48a7dedd55015351a023f4c461c89a2999869e14ad2586ce"),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "weights"
    want = set(sys.argv[2:])  # sizes and / or stems; nothing: all of them
    os.makedirs(out, exist_ok=True)
    for stem, (rev, digest) in FILES.items():
        if want and stem not in want and stem[len("LibreYOLO26")] not in want:
            continue
        path = os.path.join(out, f"{stem}.pt")
        if not (os.path.exists(path) and sha256(path) == digest):
            url = URL.format(stem=stem, rev=rev)
            print(f"downloading {url}")
            urllib.request.urlretrieve(url, path + ".part")
            os.replace(path + ".part", path)
        got = sha256(path)
        if got != digest:
            os.remove(path)
            sys.exit(f"{path}: SHA-256 {got} does not match {digest}")
        print(f"ok {path}")


if __name__ == "__main__":
    main()
