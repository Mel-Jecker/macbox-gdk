#!/bin/zsh
# Fetches official Microsoft MSVC ARM64EC CRT and Windows 11 SDK import
# libraries (ARM64X hybrid ucrt + um) into a local cache outside git so
# `cargo build --target arm64ec-pc-windows-msvc` can link with `lld-link`.
set -eu

SDK_DIR="${MACBOX_ARM64EC_SDK:-$HOME/Library/Caches/macbox-macos-arm64/arm64ec-sdk}"
MSIEXTRACT="${MSIEXTRACT:-$(command -v msiextract || echo /opt/homebrew/bin/msiextract)}"
MSIINFO="${MSIINFO:-$(command -v msiinfo || echo /opt/homebrew/bin/msiinfo)}"

[[ -x "$MSIEXTRACT" && -x "$MSIINFO" ]] || {
    echo "msitools (msiextract/msiinfo) not found: run 'brew install msitools'" >&2
    exit 1
}

if [[ -f "$SDK_DIR/crt/lib/arm64ec/msvcrt.lib" && -f "$SDK_DIR/sdk/lib/ucrt/arm64/ucrt.lib" && -f "$SDK_DIR/sdk/lib/um/arm64/kernel32.lib" ]]; then
    echo "ARM64EC SDK already present at $SDK_DIR"
    exit 0
fi

WORK="$(mktemp -d /tmp/macbox-arm64ec-sdk.XXXXXX)"
trap 'rm -rf "$WORK"' EXIT

python3 - "$SDK_DIR" "$WORK" "$MSIEXTRACT" "$MSIINFO" <<'PY'
import json, os, re, shutil, subprocess, sys, urllib.request, zipfile

sdk_dir, work, msiextract, msiinfo = sys.argv[1:5]

def fetch_json(url):
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.loads(r.read())

def download(url, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst):
        return
    print(f"downloading {os.path.basename(dst)} ...")
    with urllib.request.urlopen(url, timeout=120) as r, open(dst, "wb") as f:
        shutil.copyfileobj(r, f)

chan = fetch_json("https://aka.ms/vs/17/release/channel")
vsman_url = next(i["payloads"][0]["url"] for i in chan["channelItems"] if i["type"] == "Manifest")
man = fetch_json(vsman_url)
pkgs = man["packages"]

# 1. Pick newest non-Spectre MSVC ARM64 Desktop + Store CRT base packages (.vsix).
#    In VS 2022 17.8+, Microsoft ships ARM64X hybrid .lib archives (containing both
#    ARM64 and ARM64EC objects) under top-level lib/arm64/:
#      - CRT.ARM64.Desktop.base: static CRT (libcmt.lib, libvcruntime.lib, ...)
#      - CRT.ARM64.Store.base:   dynamic CRT (msvcrt.lib, vcruntime.lib, oldnames.lib, ...)
crt_out = os.path.join(sdk_dir, "crt", "lib", "arm64ec")
os.makedirs(crt_out, exist_ok=True)
if not os.path.exists(os.path.join(crt_out, "msvcrt.lib")):
    for kind in ("crt.arm64.desktop.base", "crt.arm64.store.base"):
        cands = []
        for p in pkgs:
            pid = p.get("id", "")
            low = pid.lower()
            if kind in low and "onecore" not in low and "spectre" not in low and "debug" not in low and p.get("payloads"):
                cands.append((p.get("version", ""), pid, p))
        assert cands, f"No Microsoft.VC.*.{kind} package found in VS manifest"
        cands.sort(key=lambda x: [int(n) for n in re.findall(r"\d+", x[0])])
        ver, pid, crt_pkg = cands[-1]
        print(f"Selected CRT package: {pid} ({ver})")
        for pl in crt_pkg["payloads"]:
            vsix = os.path.join(work, "crt", pl["fileName"])
            download(pl["url"], vsix)
            with zipfile.ZipFile(vsix) as zf:
                for name in zf.namelist():
                    norm = name.replace("\\", "/")
                    if os.path.dirname(norm).lower().endswith("/lib/arm64") and norm.lower().endswith(".lib"):
                        dst = os.path.join(crt_out, os.path.basename(norm).lower())
                        with zf.open(name) as src, open(dst, "wb") as out:
                            shutil.copyfileobj(src, out)

# 2. Pick newest Win11SDK_10.0.* package and extract ucrt + um arm64 (ARM64X) libs.
ucrt_out = os.path.join(sdk_dir, "sdk", "lib", "ucrt", "arm64")
um_out = os.path.join(sdk_dir, "sdk", "lib", "um", "arm64")
os.makedirs(ucrt_out, exist_ok=True)
os.makedirs(um_out, exist_ok=True)

if not (os.path.exists(os.path.join(ucrt_out, "ucrt.lib")) and os.path.exists(os.path.join(um_out, "kernel32.lib"))):
    sdk_cands = []
    for p in pkgs:
        pid = p.get("id", "")
        if re.fullmatch(r"Win11SDK_10\.0\.\d+", pid) and p.get("payloads"):
            sdk_cands.append((int(pid.rsplit(".", 1)[1]), pid, p))
    assert sdk_cands, "No Win11SDK_10.0.* package found in VS manifest"
    sdk_cands.sort()
    _, sdk_pid, sdk_pkg = sdk_cands[-1]
    print(f"Selected SDK package: {sdk_pid}")

    by_name = {pl["fileName"].lower(): pl for pl in sdk_pkg["payloads"]}
    wanted_msis = [
        "installers/windows sdk for windows store apps libs-x86_en-us.msi",
        "installers/windows sdk desktop libs arm64-x86_en-us.msi",
        "installers/universal crt headers libraries and sources-x86_en-us.msi",
    ]
    msi_dir = os.path.join(work, "sdk")
    os.makedirs(msi_dir, exist_ok=True)

    for rel in wanted_msis:
        pl = by_name[rel]
        msi_path = os.path.join(msi_dir, os.path.basename(pl["fileName"]))
        download(pl["url"], msi_path)
        media = subprocess.check_output([msiinfo, "export", msi_path, "Media"], text=True)
        for line in media.splitlines()[3:]:
            parts = line.split("\t")
            if len(parts) >= 4 and parts[3].lower().endswith(".cab"):
                cab_name = parts[3]
                cab_pl = by_name.get("installers/" + cab_name.lower())
                if cab_pl:
                    download(cab_pl["url"], os.path.join(msi_dir, cab_name))
        ext_dir = os.path.join(work, "extracted")
        os.makedirs(ext_dir, exist_ok=True)
        subprocess.check_call([msiextract, "-C", ext_dir, msi_path], stdout=subprocess.DEVNULL)

    for root, _, files in os.walk(os.path.join(work, "extracted")):
        low = root.replace("\\", "/").lower()
        for fn in files:
            if not fn.lower().endswith(".lib"):
                continue
            src = os.path.join(root, fn)
            if low.endswith("/ucrt/arm64"):
                shutil.copy2(src, os.path.join(ucrt_out, fn.lower()))
            elif low.endswith("/um/arm64"):
                shutil.copy2(src, os.path.join(um_out, fn.lower()))

for label, d in [("crt/lib/arm64ec", crt_out), ("sdk/lib/ucrt/arm64", ucrt_out), ("sdk/lib/um/arm64", um_out)]:
    print(f"  {label}: {len(os.listdir(d))} .lib files")
PY

echo "ARM64EC SDK ready at $SDK_DIR"
