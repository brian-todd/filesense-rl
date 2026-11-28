#!/bin/bash
# Installed as /usr/local/bin/cp, ahead of /usr/bin/cp on PATH. See the Dockerfile.
exec -a cp /usr/bin/cp --preserve=xattr "$@"
