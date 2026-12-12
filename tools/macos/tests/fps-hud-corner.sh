#!/bin/sh
# Check placement and tight drawable bounds using the bridge's HUD arithmetic.
set -eu
root=$(CDPATH='' cd -- "$(dirname -- "$0")/../../.." && pwd)
tmp=$(mktemp -d "${TMPDIR:-/tmp}/macbox-hud-test.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
{
    printf '#include <stdatomic.h>\n#include <stdlib.h>\n'
    sed -n '/^static int fps_hud_corner(void)/,/^static void fill_fps_hud(/p' "$root/tools/macos/metal-bridge.sh" | sed '$d'
    cat <<'C'
int main(int argc, char **argv)
{
    if (argc != 3) return 2;
    float origin[2];
    fps_hud_origin(origin, 960, 540, 100, 40, 6);
    if (origin[0] != atoi(argv[1]) || origin[1] != atoi(argv[2])) return 1;
    fps_hud_origin(origin, 110, 50, 100, 40, 6);
    return origin[0] != 6 || origin[1] != 6;
}
C
} > "$tmp/hud.c"
"${CC:-cc}" -std=c11 -Wall -Wextra -Werror "$tmp/hud.c" -o "$tmp/hud"
env -u MACBOX_FPS_HUD_CORNER "$tmp/hud" 6 6
MACBOX_FPS_HUD_CORNER=tl "$tmp/hud" 6 6
MACBOX_FPS_HUD_CORNER=tr "$tmp/hud" 854 6
MACBOX_FPS_HUD_CORNER=bl "$tmp/hud" 6 494
MACBOX_FPS_HUD_CORNER=br "$tmp/hud" 854 494
echo 'fps-hud-corner: ok'
