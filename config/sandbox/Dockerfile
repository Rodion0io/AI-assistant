FROM mcr.microsoft.com/powershell:7.4-ubuntu-22.04@sha256:62300a213a9293916333df2b014cd3a8f22fb0b0b65f2bb446aaf436bcf8c868

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates git python3 zsh \
    && rm -rf /var/lib/apt/lists/* \
    && install -d -o 65532 -g 65532 -m 0700 /workspace \
    && pwsh -NoLogo -NoProfile -NonInteractive -Command 'if ($PSVersionTable.PSVersion.Major -lt 7) { exit 1 }'

ENV HOME=/tmp LANG=C.UTF-8 POWERSHELL_TELEMETRY_OPTOUT=1
COPY git_transfer.py /usr/local/lib/assistant/git_transfer.py
WORKDIR /workspace
USER 65532:65532
ENTRYPOINT []
