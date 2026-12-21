"""Runs a built MIDlet in MicroEmulator on a virtual display and drives it like a person: start it, press the soft keys, type, send.
Needs xvfb-run, xdotool and ImageMagick's `import` (sudo apt install xvfb xdotool imagemagick) and the emulator jars (Maven Central)."""
import os
import shutil
import subprocess
import time

from dynamik import javame

CACHE = os.path.join(os.path.expanduser('~'), '.cache', 'v0id', 'jme')
SOFT_LEFT, SOFT_RIGHT, FIRE = (45, 324), (183, 324), (113, 324)       # the buttons of MicroEmulator's phone picture, on a 480x800 screen


def available():
    return all(shutil.which(t) for t in ('xvfb-run', 'xdotool', 'import', 'java'))


def classpath():
    return os.pathsep.join(javame.tool(name, CACHE) for name in javame.EMULATOR)


SCRIPT = r'''
set -e
click() { xdotool mousemove $1 $2; sleep 0.3; xdotool click 1; }
java -cp "$CP" org.microemu.app.Main --id minimum "$JAD" > "$OUT/emulator.log" 2>&1 &
EMU=$!
sleep "$BOOT"
click %(right)s                       # the launcher's soft key: Start
sleep "$LOAD"
import -window root "$OUT/1-ready.png"
click %(fire)s                        # fire: write a message
sleep 2
click 113 180
xdotool type --delay 90 "$TEXT"
sleep 1
import -window root "$OUT/2-typed.png"
click %(right)s                       # Send
sleep "$REPLY"
import -window root "$OUT/3-reply.png"
kill $EMU 2>/dev/null || true
'''


def run(jad, out, text='hello there', boot=12, load=8, reply=14):
    """Drives the MIDlet of `jad`; the screenshots and the emulator log end up in `out`. Returns the paths of the screenshots."""
    os.makedirs(out, exist_ok=True)
    script = SCRIPT % {'right': '%d %d' % SOFT_RIGHT, 'fire': '%d %d' % FIRE}
    env = {**os.environ, 'CP': classpath(), 'JAD': str(jad), 'OUT': str(out), 'TEXT': text, 'BOOT': str(boot), 'LOAD': str(load), 'REPLY': str(reply)}
    subprocess.run(['xvfb-run', '-a', '-s', '-screen 0 480x800x24', 'sh', '-c', script], env=env, cwd=out, capture_output=True, text=True, timeout=300)
    return {name: os.path.join(out, name + '.png') for name in ('1-ready', '2-typed', '3-reply')}


def count_color(path, rgb, tolerance=6):
    """How many pixels of the screenshot have this colour (needs Pillow)."""
    import numpy as np
    from PIL import Image
    pixels = np.asarray(Image.open(path).convert('RGB')).astype(int)
    return int((np.abs(pixels - np.array(rgb)) <= tolerance).all(axis=-1).sum())
