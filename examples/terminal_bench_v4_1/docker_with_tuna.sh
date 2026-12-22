#!/usr/bin/env bash
# Docker only. Usage: bash docker_with_tuna.sh <command> [args...]; requires Harbor and Docker Compose post_start.
set -euo pipefail
if (($# == 0)); then
    echo "Usage: bash $0 <command> [args...]" >&2
    exit 2
fi
export TB_REAL_HARBOR="$(command -v harbor)"
if [[ -z "$TB_REAL_HARBOR" ]]; then
    echo 'harbor is not on PATH' >&2
    exit 127
fi
tb_mirror_dir=$(mktemp -d)
trap 'rm -rf -- "$tb_mirror_dir"' EXIT
export TB_TUNA_COMPOSE="$tb_mirror_dir/tuna.compose.yaml"

cat > "$TB_TUNA_COMPOSE" <<'YAML'
services:
  main:
    environment:
      PIP_INDEX_URL: https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple
      UV_DEFAULT_INDEX: https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple
    post_start:
      - user: root
        command:
          - sh
          - -ec
          - |
            for file in /etc/apt/sources.list /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources; do
                [ -f "$$file" ] || continue
                sed -Ei \
                    -e 's#(https?://)(deb|ftp(\.[a-z]+)?)\.debian\.org/debian#\1mirrors.tuna.tsinghua.edu.cn/debian#g' \
                    -e 's#(https?://)security\.debian\.org(/debian-security)?/?#\1mirrors.tuna.tsinghua.edu.cn/debian-security/#g' \
                    -e 's#(https?://)([a-z]+\.)?archive\.ubuntu\.com/ubuntu#\1mirrors.tuna.tsinghua.edu.cn/ubuntu#g' \
                    -e 's#(https?://)security\.ubuntu\.com/ubuntu#\1mirrors.tuna.tsinghua.edu.cn/ubuntu#g' \
                    -e 's#(https?://)ports\.ubuntu\.com/ubuntu-ports#\1mirrors.tuna.tsinghua.edu.cn/ubuntu-ports#g' "$$file"
            done
            if [ -f /etc/apk/repositories ]; then
                sed -Ei 's#(https?://)dl-cdn\.alpinelinux\.org/alpine#\1mirrors.tuna.tsinghua.edu.cn/alpine#g' /etc/apk/repositories
            fi
YAML

cat > "$tb_mirror_dir/harbor" <<'SH'
#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == run ]]; then
    overlay="$TB_TUNA_COMPOSE"
    if [[ "${2:-}" == -c ]]; then
        overlay="$(dirname -- "$3")/mirrors-tuna.compose.yaml"
        cp -- "$TB_TUNA_COMPOSE" "$overlay"
    fi
    exec "$TB_REAL_HARBOR" "$@" --extra-docker-compose "$overlay"
fi
exec "$TB_REAL_HARBOR" "$@"
SH
chmod +x "$tb_mirror_dir/harbor"
PATH="$tb_mirror_dir:$PATH" "$@"
