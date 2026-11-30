"""下载 IWSLT14 de-en 预处理语料（约 13MB）。

默认走 hf-mirror（国内可访问）。数据不进仓库，下载后放在 data/de-en.zip，
训练脚本用 --data_zip 指过去即可；首次运行会自动解压到 data/de-en_extracted/。

用法:
    python scripts/download_data.py [--url ...] [--out data/de-en.zip]
"""

import argparse
import os
import sys
import urllib.request
import zipfile

DEFAULT_URL = ("https://hf-mirror.com/datasets/bbaaaa/iwslt14-de-en-preprocess"
               "/resolve/main/data/de-en.zip")


def main(url: str = DEFAULT_URL, out: str = "data/de-en.zip") -> None:
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    if os.path.exists(out):
        print(f"已存在: {out} ({os.path.getsize(out) / 1e6:.1f} MB)，跳过下载")
    else:
        print(f"下载: {url}")
        tmp = out + ".part"
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, out)
        print(f"完成: {out} ({os.path.getsize(out) / 1e6:.1f} MB)")

    with zipfile.ZipFile(out) as z:
        print("语料文件:")
        for name in z.namelist():
            print(f"  {name}  {z.getinfo(name).file_size / 1e6:.1f} MB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--out", default="data/de-en.zip")
    args = ap.parse_args()
    sys.exit(main(args.url, args.out))
