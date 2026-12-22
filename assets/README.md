# Screenshots

Real captures, nothing mocked up.

| file | what it shows | how it was made |
|---|---|---|
| `web-chat.png` | the `<v0id-chat>` element in headless Chrome: the demo model (`models/v0id-10m-demo.srs`), WebAssembly kernels, two turns | `python chat.py models/v0id-10m-demo.srs --backend wasm --export site/` and a page that sends two messages at temperature 0 (`can I run v0id in a browser`, `how fast is it there`); `google-chrome --headless=new --virtual-time-budget=60000 --screenshot` (the speed line is hidden: headless Chrome's virtual clock makes it meaningless) |
| `phone-chat.png` | the chat screen of the Java ME MIDlet in MicroEmulator: your message in blue, the model's reply in white with word wrap, the footer with tokens/s; the demo model (`models/v0id-10m-demo.srs`, 5 MiB), weights in RAM | `chat.py models/v0id-10m-demo.srs --backend javame --export phone/`, `python phone/build.py phone/`, run in MicroEmulator on a virtual display (`tests/emulator.py` drives it; the question is typed slowly, xdotool loses a second capital letter in a row), cropped to the phone |
| `phone-shards.png` | three MicroEmulator instances: shard 1 (layers 2..), shard 0 (layers 0..1, connected to shard 1) and the client with the chat screen; the hidden state crosses loopback sockets | `chat.py models/v0id-10m-demo.srs --backend javashards --shards 2 --export phones/`, the three JARs built, `tests/emulator.py run_trio` (the question typed slowly), each phone cropped |

The model in all the pictures is the demo model: it was trained on these docs and on question and answer pairs, and the questions asked in the pictures were in its training set,
so the answers are word for word. A question it has not seen gets a wrong answer or noise.
The speed in the footers is of a desktop JVM running the emulator, not of a phone.
