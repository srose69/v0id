"""Builds the MIDlet of an exported Java ME folder (`chat.py --export DIR --backend javame`): a .jar and a .jad for a feature phone.

  python build.py            (in the exported folder; stdlib only)

Steps: javac against the CLDC 1.1 and MIDP 2.0 API stubs (nothing outside them compiles) -> a scan of the class files for
library members CLDC does not have (the stubs are looser than the real thing: they still have Math.exp and friends) ->
ProGuard with -microedition (preverifies the classes, shrinks and obfuscates, writes class file version 1.3) -> the JAR with
the weights and the tokenizer -> the JAD. The tools are downloaded once from Maven Central into ~/.cache/v0id/jme and checked
against the published SHA-1 sums. A JDK 8 or newer is needed (java, javac, javap).
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
import zipfile

MAVEN = 'https://repo1.maven.org/maven2/'
TOOLS = {
    'cldc': 'com/github/mcpat/apistubs/cldc-1.1-stub/1.0.1/cldc-1.1-stub-1.0.1.jar',
    'midp': 'com/github/mcpat/apistubs/midp-2.0-stub/1.0/midp-2.0-stub-1.0.jar',
    'proguard': 'com/guardsquare/proguard-base/7.7.0/proguard-base-7.7.0.jar',
    'proguard-core': 'com/guardsquare/proguard-core/9.1.10/proguard-core-9.1.10.jar',
    'kotlin': 'org/jetbrains/kotlin/kotlin-stdlib/2.1.0/kotlin-stdlib-2.1.0.jar',
    'gson': 'com/google/code/gson/gson/2.11.0/gson-2.11.0.jar',
    'log4j-api': 'org/apache/logging/log4j/log4j-api/2.24.2/log4j-api-2.24.2.jar',
    'log4j-core': 'org/apache/logging/log4j/log4j-core/2.24.2/log4j-core-2.24.2.jar',
    'json': 'org/json/json/20231013/json-20231013.jar',
}
# MicroEmulator, to run the MIDlet on a desktop (tests/test_emulator.py): the launcher and what it loads, in class path order
EMULATOR = ['microemulator', 'microemu-javase-swing', 'microemu-javase', 'microemu-midp', 'microemu-cldc', 'microemu-device-large',
            'microemu-device-resizable', 'microemu-device-minimum']
for _name in EMULATOR:
    TOOLS[_name] = f'org/microemu/{_name}/2.0.4/{_name}-2.0.4.jar'

# What CLDC 1.1 has of the classes with a big API: the members this code base may use. Anything else is reported.
ALLOWED = {
    'java/lang/Object': {'<init>', 'getClass', 'toString', 'equals', 'hashCode'},
    'java/lang/Math': {'sqrt', 'floor', 'ceil', 'abs', 'min', 'max', 'sin', 'cos', 'tan'},
    'java/lang/String': {'charAt', 'length', 'indexOf', 'trim', 'valueOf', 'toString', 'equals', 'substring', 'concat', '<init>'},
    'java/lang/StringBuffer': {'<init>', 'append', 'toString', 'setLength', 'length'},
    'java/lang/Float': {'intBitsToFloat', 'floatToIntBits', 'isNaN', 'isInfinite'},
    'java/lang/Double': {'longBitsToDouble', 'doubleToLongBits', 'POSITIVE_INFINITY'},
    'java/lang/System': {'arraycopy', 'currentTimeMillis', 'out'},
    'java/lang/Thread': {'<init>', 'start', 'sleep'},
    'java/lang/Runnable': {'run'},
    'java/lang/Throwable': {'toString', 'getMessage', 'printStackTrace'},
    'java/io/PrintStream': {'println', 'print'},
    'java/util/Vector': {'<init>', 'addElement', 'elementAt', 'size'},
    'java/io/InputStream': {'read', 'close'},
    'java/io/OutputStream': {'write', 'flush', 'close'},
    'java/io/DataInputStream': {'<init>', 'readInt', 'readFloat', 'readFully', 'close'},
    'java/io/DataOutputStream': {'<init>', 'writeInt', 'writeFloat', 'flush', 'close'},
    'java/io/ByteArrayOutputStream': {'<init>', 'write', 'toByteArray'},
    'java/io/IOException': {'<init>'},
    'java/lang/Class': {'getResourceAsStream'},
    'java/lang/Runtime': {'getRuntime', 'freeMemory', 'totalMemory', 'gc'},
}
SAFE_CLASSES = {'java/lang/RuntimeException', 'java/lang/IllegalArgumentException', 'java/lang/Exception', 'java/lang/Error',
                'java/lang/InterruptedException', 'java/lang/Integer', 'java/lang/Long', 'java/lang/Boolean', 'java/lang/Character', 'java/lang/Byte', 'java/lang/Short'}
OUR_CLASSES = ('v0id/', 'v0text/', 'V0id', 'javax/microedition/')


def tool(name, cache):
    """The path of a build tool, downloaded (and its SHA-1 checked) on first use."""
    path = os.path.join(cache, os.path.basename(TOOLS[name]))
    if not os.path.exists(path):
        os.makedirs(cache, exist_ok=True)
        data = urllib.request.urlopen(MAVEN + TOOLS[name], timeout=120).read()
        want = urllib.request.urlopen(MAVEN + TOOLS[name] + '.sha1', timeout=60).read().decode().split()[0].strip()
        if hashlib.sha1(data).hexdigest() != want:
            raise RuntimeError(f'{name}: the SHA-1 of the download does not match Maven Central')
        with open(path + '.part', 'wb') as stream:
            stream.write(data)
        os.replace(path + '.part', path)
    return path


def jdk(name):
    for candidate in (os.environ.get(name.upper()), name, os.path.expanduser(f'~/.sdkman/candidates/java/current/bin/{name}')):
        if candidate and shutil.which(candidate):
            return shutil.which(candidate)
    raise RuntimeError(f'{name} not found: install a JDK 8 or newer')


def conformance(classes, javap=None):
    """Library members the class files use that CLDC 1.1 does not have (empty list = fine)."""
    javap = javap or jdk('javap')
    names = [os.path.join(root, f) for root, _, files in os.walk(classes) for f in files if f.endswith('.class')]
    problems = set()
    for start in range(0, len(names), 40):
        out = subprocess.run([javap, '-v', '-p', *names[start:start + 40]], capture_output=True, text=True, check=True).stdout
        for line in out.splitlines():
            m = re.match(r'\s+#\d+ = (Methodref|Fieldref|InterfaceMethodref|Class)\s+\S+\s+// (.*)$', line)
            if not m:
                continue
            kind, ref = m.groups()
            if kind == 'Class':
                owner, member = ref.strip('"'), None
            else:
                owner, member = ref.split('.', 1)[0].strip('"'), ref.split('.', 1)[1].split(':')[0].strip('"')
            if owner.startswith(('[', *OUR_CLASSES)) or not owner.startswith('java/'):
                continue
            if owner in SAFE_CLASSES:
                continue
            if owner in ALLOWED:
                if member is not None and member not in ALLOWED[owner]:
                    problems.add(f'{owner}.{member}')
            elif kind != 'Class' or owner not in ('java/lang/Object',):
                problems.add(f'{owner}' + (f'.{member}' if member else '') + ' (not a CLDC class or not allowed here)')
    # class files of version 47 (Java 1.3) cannot load a class literal with ldc (that needs version 49): the phone's verifier throws
    for start in range(0, len(names), 40):
        out = subprocess.run([javap, '-c', '-p', *names[start:start + 40]], capture_output=True, text=True, check=True).stdout
        for line in out.splitlines():
            if re.search(r'\bldc(_w)?\s+#\d+\s+// class ', line):
                problems.add('a class literal (ldc of a class): ' + line.split('// class', 1)[1].strip() + ' (illegal in class file version 47; use getClass() on an instance)')
    return sorted(problems)


def build(folder, out=None, cache=None, keep_api=False):
    """keep_api: do not obfuscate or shrink the model and text packages, so that other code can call them (tests do)."""
    folder = os.path.abspath(folder)
    out = out or folder
    cache = cache or os.path.join(os.path.expanduser('~'), '.cache', 'v0id', 'jme')
    javac, java = jdk('javac'), jdk('java')
    cldc, midp = tool('cldc', cache), tool('midp', cache)
    work = os.path.join(out, 'build')
    classes = os.path.join(work, 'classes')
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(classes)
    sources = [os.path.join(root, f) for root, _, files in os.walk(os.path.join(folder, 'src')) for f in files if f.endswith('.java')]
    done = subprocess.run([javac, '-nowarn', '-source', '8', '-target', '8', '-bootclasspath', os.pathsep.join([cldc, midp]), '-d', classes, *sources],
                          capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError('javac against CLDC 1.1 / MIDP 2.0 failed:\n' + done.stderr[-4000:])
    problems = conformance(classes)
    if problems:
        raise RuntimeError('library members CLDC 1.1 does not have:\n  ' + '\n  '.join(problems))
    shrunk = os.path.join(work, 'classes.jar')
    config = os.path.join(work, 'proguard.pro')
    with open(config, 'w', encoding='utf-8') as stream:
        stream.write(f'-injars {classes}\n-outjars {shrunk}\n-libraryjars {cldc}\n-libraryjars {midp}\n-microedition\n-target 1.3\n'
                     '-dontnote\n-dontoptimize\n-allowaccessmodification\n-keep public class * extends javax.microedition.midlet.MIDlet\n'
                     + ('-dontobfuscate\n-keep class v0id.** { *; }\n-keep class v0text.** { *; }\n' if keep_api else ''))
    jars = [tool(n, cache) for n in ('proguard', 'proguard-core', 'kotlin', 'gson', 'log4j-api', 'log4j-core', 'json')]
    done = subprocess.run([java, '-cp', os.pathsep.join(jars), 'proguard.ProGuard', f'@{config}'], capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError('ProGuard failed:\n' + (done.stdout + done.stderr)[-4000:])
    package = {'name': 'V0id', 'midlet': 'V0idMidlet', 'jad': {}}
    if os.path.exists(os.path.join(folder, 'package.json')):
        with open(os.path.join(folder, 'package.json'), encoding='utf-8') as stream:
            package.update(json.load(stream))
    name, midlet = package['name'], package['midlet']
    manifest = (f'MIDlet-1: {name}, , {midlet}\nMIDlet-Name: {name}\nMIDlet-Vendor: v0id\nMIDlet-Version: 1.0.0\n'
                'MicroEdition-Configuration: CLDC-1.1\nMicroEdition-Profile: MIDP-2.0\n')
    extra = ''.join(f'{k}: {v}\n' for k, v in package['jad'].items())     # attributes the phone's owner edits live in the JAD
    jar = os.path.join(out, f'{name}.jar')
    with zipfile.ZipFile(shrunk) as src, zipfile.ZipFile(jar, 'w', zipfile.ZIP_DEFLATED) as dst:
        dst.writestr('META-INF/MANIFEST.MF', manifest)
        for item in src.infolist():
            if not item.filename.startswith('META-INF/'):
                dst.writestr(item.filename, src.read(item))
        for resource in sorted(os.listdir(os.path.join(folder, 'res'))) if os.path.isdir(os.path.join(folder, 'res')) else []:
            dst.write(os.path.join(folder, 'res', resource), resource)
    with open(os.path.join(out, f'{name}.jad'), 'w', encoding='utf-8') as stream:
        stream.write(manifest + extra + f'MIDlet-Jar-URL: {name}.jar\nMIDlet-Jar-Size: {os.path.getsize(jar)}\n')
    return jar


if __name__ == '__main__':
    target = sys.argv[1] if len(sys.argv) > 1 else '.'
    print(build(target))
