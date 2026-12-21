"""Runs a built MIDlet in MicroEmulator on a virtual display and drives it like a person: start it, press the soft keys, type, send.
Needs xvfb-run, xdotool and ImageMagick's `import` (sudo apt install xvfb xdotool imagemagick) and the emulator jars (Maven Central)."""
import os
import shutil
import signal
import subprocess
import time

from dynamik import javame

CACHE = os.path.join(os.path.expanduser('~'), '.cache', 'v0id', 'jme')
SOFT_LEFT, SOFT_RIGHT, FIRE = (45, 324), (183, 324), (113, 324)       # the buttons of MicroEmulator's phone picture, on a 480x800 screen


def available():
    return all(shutil.which(t) for t in ('xvfb-run', 'xdotool', 'import', 'java'))


def run_script(argv, env, cwd, timeout):
    """Runs a script and, whatever happens, kills everything it started (emulators, virtual displays): they live in one process group."""
    proc = subprocess.Popen(argv, env=env, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    try:
        proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        pass
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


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
    run_script(['xvfb-run', '-a', '-s', '-screen 0 480x800x24', 'sh', '-c', script], env, out, 300)
    return {name: os.path.join(out, name + '.png') for name in ('1-ready', '2-typed', '3-reply')}


def count_color(path, rgb, tolerance=6):
    """How many pixels of the screenshot have this colour (needs Pillow)."""
    import numpy as np
    from PIL import Image
    pixels = np.asarray(Image.open(path).convert('RGB')).astype(int)
    return int((np.abs(pixels - np.array(rgb)) <= tolerance).all(axis=-1).sum())


TRIO = r'''
set -e
CP="$CP"
for d in 91 92 93; do Xvfb :$d -screen 0 480x800x24 >/dev/null 2>&1 & done
sleep 2
click() { DISPLAY=:$1 xdotool mousemove $2 $3; sleep 0.3; DISPLAY=:$1 xdotool click 1; }
start() { DISPLAY=:$1 java -cp "$CP" org.microemu.app.Main --id minimum "$2" > "$OUT/log$1.txt" 2>&1 & sleep 9; click $1 183 324; sleep ${3:-8}; }
start 91 "$SHARD1"
start 92 "$SHARD0"
start 93 "$CLIENT" 10
for d in 91 92 93; do DISPLAY=:$d import -window root "$OUT/ready_$d.png"; done
click 93 113 324; sleep 2; click 93 113 180
DISPLAY=:93 xdotool type --delay 90 "$TEXT"; sleep 1
click 93 183 324
for i in $(seq 1 $WAIT); do grep -q "tok/s" "$OUT/log93.txt" && break; sleep 1; done
sleep 2
for d in 91 92 93; do DISPLAY=:$d import -window root "$OUT/done_$d.png"; done
kill $(jobs -p) 2>/dev/null || true
'''


def run_trio(folder, out, text='hello there', wait=90):
    """Runs shard1, shard0 and the client of an exported `javashards` folder in three MicroEmulators (three virtual displays), the shards
    talking over loopback sockets (two free ports, written into the JADs). Returns the paths of the logs and screenshots."""
    import socket
    os.makedirs(out, exist_ok=True)
    ports = []
    for _ in range(2):
        s = socket.socket()
        s.bind(('127.0.0.1', 0))
        ports.append(s.getsockname()[1])
        s.close()
    p0, p1 = ports
    jads = {}
    for name, jad, edits in (('shard1', 'V0idShard1.jad', [('Shard-Listen: 5002', f'Shard-Listen: {p1}')]),
                             ('shard0', 'V0idShard0.jad', [('Shard-Listen: 5001', f'Shard-Listen: {p0}'), ('socket://NEXT_HOST:5002', f'socket://127.0.0.1:{p1}')]),
                             ('client', 'V0idClient.jad', [('socket://FIRST_HOST:5001', f'socket://127.0.0.1:{p0}')])):
        text_ = open(os.path.join(folder, name, jad), encoding='utf-8').read()
        for old, new in edits:
            assert old in text_, old
            text_ = text_.replace(old, new)
        jads[name] = os.path.join(out, jad)
        with open(jads[name], 'w', encoding='utf-8') as stream:
            stream.write(text_)
        for extra in ('.jar',):
            shutil.copy(os.path.join(folder, name, jad.replace('.jad', extra)), os.path.join(out, jad.replace('.jad', extra)))
    env = {**os.environ, 'CP': classpath(), 'OUT': str(out), 'TEXT': text, 'WAIT': str(wait), 'SHARD1': jads['shard1'], 'SHARD0': jads['shard0'], 'CLIENT': jads['client']}
    run_script(['sh', '-c', TRIO], env, out, 400)
    return {'log': {d: os.path.join(out, f'log{d}.txt') for d in (91, 92, 93)}, **{f'{k}_{d}': os.path.join(out, f'{k}_{d}.png') for k in ('ready', 'done') for d in (91, 92, 93)}}
