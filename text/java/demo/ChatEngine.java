import v0text.Generate;

/** What the chat screen needs from a model, wherever it runs: this phone, or other phones holding shards of it. */
public interface ChatEngine extends Generate.Forward {
    int vocab();

    int contextLen();

    int chunk();
}
