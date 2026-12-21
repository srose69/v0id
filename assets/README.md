# Screenshots

Real captures, nothing mocked up.

| file | what it shows | how it was made |
|---|---|---|
| `web-chat.png` | the `<v0id-chat>` element in headless Chrome: the 33M model, WebAssembly kernels on 8 workers, two turns | `python chat.py model.srs --backend wasm --export site/` and a page that sends two messages; `google-chrome --headless=new --screenshot` (the speed line is hidden: headless Chrome's virtual clock makes it meaningless; `Date.now` is fixed to 4 and 5 so that the sampling seeds, and so the replies, are reproducible) |
| `phone-chat.png` | the chat screen of the Java ME MIDlet in MicroEmulator: your message in blue, the model's reply in white with word wrap, the footer with tokens/s; the weights were read from the record store (offload mode) | `chat.py pocket.srs --backend javame --export phone/`, `python phone/build.py phone/`, run in MicroEmulator on a virtual display (`tests/emulator.py` drives it) |
| `phone-shards.png` | three MicroEmulator instances: shard 1 (layers 2..), shard 0 (layers 0..1, connected to shard 1) and the client with the chat screen; the hidden state crosses loopback sockets | `chat.py pocket.srs --backend javashards --shards 2 --export phones/`, the three JARs built, `tests/emulator.py run_trio` |

The model in the web picture is a pre-trained base checkpoint (step 3000, no instruction tuning), so its replies are web-forum noise, not answers.
The model in the phone pictures has random weights (a 0.24M-parameter `v0id-pocket` with a 2k vocabulary), so the text is noise: the pictures show the
screens and the plumbing, not the quality of a trained model. The speed in the footers is of a desktop JVM running the emulator, not of a phone.
