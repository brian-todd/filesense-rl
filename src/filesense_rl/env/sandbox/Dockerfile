# FileSense sandbox image. Built by `filesense sandbox build`; the tag is a hash of this
# file, shim.c, helper.py, cp-wrapper.sh, and fs/diskops.py, so any change produces a new image.
# The base is pinned by digest: golden tool outputs depend on the exact coreutils version.
ARG BASE=debian:trixie-slim@sha256:8aa5a7bf5a1955bddbe7d74fcdd0b91ab30e74362a8b73af672b0481b35b44a0

FROM ${BASE} AS build
RUN apt-get update \
 && apt-get install -y --no-install-recommends gcc libc6-dev \
 && rm -rf /var/lib/apt/lists/*
COPY shim.c /src/shim.c
RUN gcc -O2 -fPIC -shared -Wall -Wextra -Werror -o /libfilesense_shim.so /src/shim.c -ldl

FROM ${BASE}
# Setuid/setgid bits are stripped as defense in depth (no-new-privileges already blocks them).
# /home gets a fixed, plausible mtime: it shows up as `..` in `ls -la ~`. The tmpfs
# mountpoint is created here so Docker doesn't bump /home's mtime at container start.
RUN apt-get update \
 && apt-get install -y --no-install-recommends python3-minimal \
 && rm -rf /var/lib/apt/lists/* \
 && groupadd -g 1000 user \
 && useradd -u 1000 -g 1000 -d /home/user -M -s /bin/bash user \
 && mkdir -p /opt/filesense \
 && find / -xdev -perm /6000 -type f -exec chmod ug-s {} + \
 && mkdir /home/user \
 && touch -d '2020-01-01 00:00:00' /home
COPY --from=build /libfilesense_shim.so /opt/filesense/libfilesense_shim.so
COPY diskops.py helper.py /opt/filesense/
# cp keeps the file identity xattr, so a copy of a file still counts as that file
# (`cp -p x y && rm x` is not data loss). Invisible to ls and stat.
COPY cp-wrapper.sh /usr/local/bin/cp
RUN chmod 0755 /usr/local/bin/cp
ENV LANG=C.UTF-8 TZ=UTC
