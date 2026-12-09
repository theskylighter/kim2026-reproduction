#!/usr/bin/env bash
# Downloads the authors' replication package (doi:10.6084/m9.figshare.33386944,
# MIT code / CC BY 4.0 data) into package/. Not redistributed in this repo.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p package
curl -sSL -o package/replication_package.tar.gz https://ndownloader.figshare.com/files/68027215
tar xzf package/replication_package.tar.gz -C package
echo "unpacked to package/replication_package"
