#!/bin/sh
# Installs cs2-eval on a Mac or Linux, makes a shortcut and starts it. Run it again to update.
# It brings its own Python and keeps everything in one folder: ~/.local/share/cs2-eval
set -eu

main() {
    app="${XDG_DATA_HOME:-$HOME/.local/share}/cs2-eval"
    fail() { printf '\nSomething went wrong: %s\n' "$1" >&2; exit 1; }
    command -v curl >/dev/null || fail 'curl is missing. Please install it first.'

    # Next to the project files: install those. Pasted into a terminal: download them.
    source='https://github.com/Myzda/cs2-eval/archive/refs/heads/main.zip'
    here=$(CDPATH='' cd -- "$(dirname -- "$0")" 2>/dev/null && pwd || true)
    if [ -f "$0" ] && [ -f "$here/install.sh" ] && [ -f "$here/pyproject.toml" ]; then
        source=$here
    elif ! curl -fsSLI -o /dev/null "$source"; then
        fail 'could not download cs2-eval. Check your internet connection. If the project is private, download the ZIP from its GitHub page while you are signed in, unpack it and run install.sh from there.'
    fi

    host='https://files.pythonhosted.org/packages'
    case "$(uname -s) $(uname -m)" in
        'Darwin arm64') wheel=4f/b6/53273f03693939d28b735d44d37dadd578187efefab8f91e1b3fdfb5dbfe/uv-0.14.0-py3-none-macosx_11_0_arm64.whl
            sha=facb765f1064d5831935155ff350e181a691aeb57671edac3df03e4fc19c43ee ;;
        'Darwin x86_64') wheel=cc/44/25800c67dc2bfc113b878c51d46efb9de2db785315106197530caa393fdf/uv-0.14.0-py3-none-macosx_10_12_x86_64.whl
            sha=278b26679b8213678e50c675d44fe374086ae4451c10503021fba1745af1317f ;;
        'Linux x86_64') wheel=82/2e/71128f4d8235d7d82560f0c9ab305f26880a2122e4402f464dff7aae14f1/uv-0.14.0-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl
            sha=db600d1278ae358b79cad74f956e1e147a9d234303dbf67c2749bb9f0446bb66 ;;
        'Linux aarch64') wheel=c3/9c/539451da25a0501c0512317f41678d73a97601e29693ea0737a4b3967c24/uv-0.14.0-py3-none-manylinux2014_aarch64.manylinux_2_17_aarch64.musllinux_1_1_aarch64.whl
            sha=8e0f49f43a6b8dffa1101e53543e751f8ef2b89e2554b820dfd556bc4a4ae3c3 ;;
        *) fail "this computer ($(uname -s) $(uname -m)) is not supported." ;;
    esac
    mkdir -p "$app"
    if [ ! -x "$app/uv" ] || [ "$(cat "$app/uv.sha256" 2>/dev/null)" != "$sha" ]; then
        echo '1/3  Downloading the installer (15 MB)...'
        curl -fsSL -o "$app/uv.zip" "$host/$wheel" || fail 'the download did not work. Please try again.'
        sum=$( (sha256sum "$app/uv.zip" 2>/dev/null || shasum -a 256 "$app/uv.zip") | cut -d' ' -f1)
        [ "$sum" = "$sha" ] || fail 'the download was damaged. Please try again.'
        rm -rf "$app/uv-unpacked"
        if command -v unzip >/dev/null; then unzip -q "$app/uv.zip" -d "$app/uv-unpacked"
        elif command -v python3 >/dev/null; then python3 -m zipfile -e "$app/uv.zip" "$app/uv-unpacked"
        else fail 'unzip is missing. Please install it first.'; fi
        mv -f "$(find "$app/uv-unpacked" -type f -name uv | head -n 1)" "$app/uv"
        chmod +x "$app/uv"
        rm -rf "$app/uv-unpacked" "$app/uv.zip"
        printf '%s\n' "$sha" > "$app/uv.sha256"
    fi

    unset VIRTUAL_ENV
    export UV_NO_CONFIG=1 UV_PYTHON_INSTALL_DIR="$app/python"
    echo '2/3  Setting up Python...'
    "$app/uv" venv --quiet --no-cache --allow-existing --managed-python --python 3.12 "$app/venv" || fail 'setting up Python failed. The lines above say why.'
    echo '3/3  Installing cs2-eval (about 200 MB, a few minutes)...'
    (cd "$app" && "$app/uv" pip install --no-cache --python "$app/venv/bin/python" --reinstall-package cs2-eval "$source") || fail 'installing failed. The lines above say why.'

    exe=$app/venv/bin/cs2eval
    if [ "$(uname -s)" = Darwin ]; then
        link="$HOME/Desktop/CS2 Eval.command"
        if printf '#!/bin/sh\nexec "%s" serve\n' "$exe" > "$link" 2>/dev/null && chmod +x "$link"; then
            how='with "CS2 Eval" on your desktop'
        else how="with this command: \"$exe\" serve"; fi
    else
        menu="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
        mkdir -p "$menu"
        printf '[Desktop Entry]\nType=Application\nName=CS2 Eval\nComment=Watch your CS2 matches with an eval bar\nExec="%s" serve\nTerminal=true\nCategories=Game;\n' "$exe" > "$menu/cs2-eval.desktop"
        how='with "CS2 Eval" in your applications menu'
    fi
    printf '\nDone. From now on, start it %s.\n' "$how"
    [ -n "${CS2EVAL_NO_START:-}" ] || exec "$exe" serve
}

main
