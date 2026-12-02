#!/usr/bin/env bash
set -euo pipefail
# This creates a read-only POSIX view; checkpoint files are not copied to GPFS.
: "${SAGE_S3_URI:?Set the s3://bucket/prefix checkpoint URI}"
: "${SAGE_S3_ENDPOINT:?Set the S3-compatible endpoint URL}"
case "$SAGE_S3_URI" in s3://*) ;; *) echo 'SAGE_S3_URI must start with s3://' >&2; exit 2 ;; esac
SAGE_MODEL_DIR="${SAGE_MODEL_DIR:-/tmp/mubench-sage-s3}"
RCLONE="${SAGE_RCLONE_BINARY:-rclone}"
mkdir -p "$SAGE_MODEL_DIR"
if mountpoint -q "$SAGE_MODEL_DIR"; then
  echo "An existing mount occupies $SAGE_MODEL_DIR; inspect it before reuse" >&2
  exit 2
fi
ENV_AUTH=true
if [[ "${SAGE_S3_ANONYMOUS:-0}" == 1 ]]; then ENV_AUTH=false; fi
# Internal object storage must not traverse an Internet proxy.
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
exec "$RCLONE" mount ":s3:${SAGE_S3_URI#s3://}" "$SAGE_MODEL_DIR" \
  --s3-provider Other --s3-endpoint "$SAGE_S3_ENDPOINT" \
  --s3-env-auth="$ENV_AUTH" --s3-force-path-style --s3-no-check-bucket \
  --read-only --vfs-cache-mode off --buffer-size 64M \
  --vfs-read-chunk-size 64M --vfs-read-chunk-size-limit 256M \
  --dir-cache-time 12h --file-perms 0444 --dir-perms 0555 \
  --daemon --daemon-wait 30s
