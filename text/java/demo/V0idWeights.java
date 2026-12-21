import java.io.DataInputStream;
import java.io.IOException;
import java.io.InputStream;
import javax.microedition.rms.RecordStore;
import javax.microedition.rms.RecordStoreException;

/**
 * Where a phone gets its weights from, always ending in one byte[] in RAM: the JAR (a resource), or the record store (RMS), which a
 * provisioning sender can fill over the network so that the JAR stays small (old phones allow 64-500 KB of JAR). RMS records are
 * small, so the blob is kept as a header record (its size) and chunks of 16000 bytes.
 */
final class V0idWeights {
    private V0idWeights() {}

    static final int OP_WEIGHTS = 3;
    private static final int CHUNK = 16000;

    static byte[] fromJar(Object owner, String name, int size) throws IOException {
        InputStream in = owner.getClass().getResourceAsStream(name);   // not V0idWeights.class: a class literal is illegal in class files of version 47
        if (in == null) return null;
        try {
            byte[] data = new byte[size];
            int got = 0;
            while (got < size) {
                int n = in.read(data, got, size - got);
                if (n < 0) break;
                got += n;
            }
            return got == size ? data : null;
        } finally {
            in.close();
        }
    }

    static byte[] resource(Object owner, String name) throws IOException {
        InputStream in = owner.getClass().getResourceAsStream(name);
        java.io.ByteArrayOutputStream out = new java.io.ByteArrayOutputStream();
        byte[] chunk = new byte[2048];
        for (int n; (n = in.read(chunk, 0, chunk.length)) > 0;) out.write(chunk, 0, n);
        in.close();
        return out.toByteArray();
    }

    /** The blob in the record store, or null if there is none (or it is not size bytes). */
    static byte[] fromRms(String store, int size) {
        RecordStore rs = null;
        try {
            rs = RecordStore.openRecordStore(store, false);
            if (rs.getNumRecords() < 2) return null;
            byte[] head = rs.getRecord(1);
            int stored = (head[0] & 255) << 24 | (head[1] & 255) << 16 | (head[2] & 255) << 8 | (head[3] & 255);
            if (stored != size) return null;
            byte[] data = new byte[size];
            int got = 0;
            for (int id = 2; got < size; id++) {
                byte[] part = rs.getRecord(id);
                System.arraycopy(part, 0, data, got, part.length);
                got += part.length;
            }
            return data;
        } catch (RecordStoreException e) {
            return null;
        } finally {
            try {
                if (rs != null) rs.closeRecordStore();
            } catch (RecordStoreException e) {
                // nothing to do
            }
        }
    }

    static void toRms(String store, byte[] data) throws RecordStoreException {
        try {
            RecordStore.deleteRecordStore(store);
        } catch (RecordStoreException e) {
            // there was none
        }
        RecordStore rs = RecordStore.openRecordStore(store, true);
        try {
            byte[] head = {(byte) (data.length >> 24), (byte) (data.length >> 16), (byte) (data.length >> 8), (byte) data.length};
            rs.addRecord(head, 0, 4);
            for (int off = 0; off < data.length; off += CHUNK) rs.addRecord(data, off, Math.min(CHUNK, data.length - off));
        } finally {
            rs.closeRecordStore();
        }
    }

    /** Reads a provisioning frame (the op is already consumed): int size, then the bytes. */
    static byte[] receive(DataInputStream in) throws IOException {
        int size = in.readInt();
        byte[] data = new byte[size];
        in.readFully(data);
        return data;
    }

    /** The blob from the JAR, else from RMS, else null. */
    static byte[] load(Object owner, String jarName, String store, int size) throws IOException {
        byte[] data = fromJar(owner, jarName, size);
        return data != null ? data : fromRms(store, size);
    }
}
