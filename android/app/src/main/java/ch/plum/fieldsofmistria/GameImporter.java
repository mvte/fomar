package ch.plum.fieldsofmistria;

import android.content.ContentResolver;
import android.content.Context;
import android.database.Cursor;
import android.net.Uri;
import android.os.ParcelFileDescriptor;
import android.os.StatFs;
import android.provider.DocumentsContract;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.io.RandomAccessFile;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.zip.Inflater;
import java.util.zip.InflaterInputStream;

/**
 * Clean-room, version-agnostic SAF folder & ZIP/ZIP64 importer for the player's own Linux x86-64
 * installation of Fields of Mistria (FieldsOfMistria, assets.zip, Maybe.toml, libfmod*.so.14).
 *
 * The APK contains zero copyrighted game data. Binary ELF64 x86-64 validation runs fail-fast
 * before copying large archives.
 */
final class GameImporter {
    interface Progress {
        void update(String label, long done, long total, long bytesPerSecond);
    }

    static final class Result {
        final boolean ok;
        final String message;
        Result(boolean ok, String message) {
            this.ok = ok;
            this.message = message;
        }
    }

    private static final String[] REQUIRED_ELFS = {
        "FieldsOfMistria", "libfmod.so.14", "libfmodstudio.so.14"
    };

    private static final Set<String> WANTED_FILES = new HashSet<>(Arrays.asList(
        "FieldsOfMistria",
        "libfmod.so.14",
        "libfmodstudio.so.14",
        "assets.zip",
        "Maybe.toml"
    ));

    private final Context ctx;
    private final ContentResolver cr;
    private final File dest;
    private final Progress progress;
    private volatile boolean cancelled;
    private long done, total, t0, lastUi;
    private final byte[] buf = new byte[1 << 20];

    GameImporter(Context ctx, File dest, Progress progress) {
        this.ctx = ctx.getApplicationContext();
        this.cr = this.ctx.getContentResolver();
        this.dest = dest;
        this.progress = progress;
    }

    void cancel() { cancelled = true; }

    static boolean installed(File dir) {
        if (dir == null || !dir.isDirectory()) return false;
        return new File(dir, "FieldsOfMistria").isFile()
                && new File(dir, "Maybe.toml").isFile() && new File(dir, "Maybe.toml").length() > 0
                && new File(dir, "assets.zip").isFile()
                && new File(dir, "libfmod.so.14").isFile()
                && new File(dir, "libfmodstudio.so.14").isFile();
    }

    /** Verifies Linux ELF64 + EM_X86_64 (62). */
    static boolean isElf64X86_64(File f) {
        try (RandomAccessFile rf = new RandomAccessFile(f, "r")) {
            if (rf.length() < 64) return false;
            if (rf.readUnsignedByte() != 0x7f || rf.readUnsignedByte() != 'E'
                    || rf.readUnsignedByte() != 'L' || rf.readUnsignedByte() != 'F') return false;
            int eiClass = rf.readUnsignedByte();
            int eiData = rf.readUnsignedByte();
            if (eiClass != 2 || eiData != 1) return false;
            rf.seek(18);
            int eMachine = rf.readUnsignedByte() | (rf.readUnsignedByte() << 8);
            return eMachine == 62;
        } catch (IOException e) {
            return false;
        }
    }

    static long freeBytes(File dir) {
        dir.mkdirs();
        return new StatFs(dir.getAbsolutePath()).getAvailableBytes();
    }

    private static int importPriority(String name) {
        if ("FieldsOfMistria".equals(name)) return 0;
        if ("libfmod.so.14".equals(name)) return 1;
        if ("libfmodstudio.so.14".equals(name)) return 2;
        if ("Maybe.toml".equals(name)) return 3;
        return 4;
    }

    private static boolean isElfTarget(String name) {
        for (String s : REQUIRED_ELFS) if (s.equals(name)) return true;
        return false;
    }

    /* ---- SAF Folder Import ---- */
    private static final class Doc {
        String id;
        String name;
        long size;
    }

    private String findRootDocId(Uri tree, String docId, int depth) {
        boolean hasExe = false, hasAssets = false;
        List<String> subDirs = new ArrayList<>();
        Uri children = DocumentsContract.buildChildDocumentsUriUsingTree(tree, docId);
        try (Cursor c = cr.query(children, new String[] {
                DocumentsContract.Document.COLUMN_DOCUMENT_ID,
                DocumentsContract.Document.COLUMN_DISPLAY_NAME,
                DocumentsContract.Document.COLUMN_MIME_TYPE
        }, null, null, null)) {
            if (c == null) return null;
            while (c.moveToNext()) {
                String id = c.getString(0);
                String name = c.getString(1);
                String mime = c.getString(2);
                if (DocumentsContract.Document.MIME_TYPE_DIR.equals(mime)) {
                    if (depth < 3) subDirs.add(id);
                } else {
                    if ("FieldsOfMistria".equals(name)) hasExe = true;
                    else if ("assets.zip".equals(name)) hasAssets = true;
                }
            }
        }
        if (hasExe && hasAssets) return docId;
        for (String sub : subDirs) {
            String found = findRootDocId(tree, sub, depth + 1);
            if (found != null) return found;
        }
        return null;
    }

    Result importTree(Uri tree) {
        try {
            progress.update(ctx.getString(R.string.import_scanning), 0, 1, 0);
            String rootId = findRootDocId(tree, DocumentsContract.getTreeDocumentId(tree), 0);
            if (rootId == null) {
                return new Result(false, ctx.getString(R.string.import_err_missing));
            }
            List<Doc> files = new ArrayList<>();
            Uri children = DocumentsContract.buildChildDocumentsUriUsingTree(tree, rootId);
            try (Cursor c = cr.query(children, new String[] {
                    DocumentsContract.Document.COLUMN_DOCUMENT_ID,
                    DocumentsContract.Document.COLUMN_DISPLAY_NAME,
                    DocumentsContract.Document.COLUMN_MIME_TYPE,
                    DocumentsContract.Document.COLUMN_SIZE
            }, null, null, null)) {
                if (c != null) {
                    while (c.moveToNext() && !cancelled) {
                        String id = c.getString(0);
                        String name = c.getString(1);
                        String mime = c.getString(2);
                        long size = c.isNull(3) ? 0 : c.getLong(3);
                        if (DocumentsContract.Document.MIME_TYPE_DIR.equals(mime)) continue;
                        if (!WANTED_FILES.contains(name)) continue;
                        Doc d = new Doc();
                        d.id = id;
                        d.name = name;
                        d.size = size;
                        files.add(d);
                    }
                }
            }
            if (cancelled) return new Result(false, ctx.getString(R.string.import_cancelled));

            Set<String> foundNames = new HashSet<>();
            for (Doc d : files) foundNames.add(d.name);
            if (!foundNames.containsAll(WANTED_FILES)) {
                return new Result(false, ctx.getString(R.string.import_err_missing));
            }

            Collections.sort(files, (a, b) -> Integer.compare(importPriority(a.name), importPriority(b.name)));

            total = 0;
            long need = 0;
            for (Doc d : files) {
                total += Math.max(0L, d.size);
                File out = new File(dest, d.name);
                if (!(out.isFile() && d.size > 0 && out.length() == d.size)) need += Math.max(0L, d.size);
            }
            long avail = freeBytes(dest);
            if (need > avail - (200L << 20)) {
                return new Result(false, ctx.getString(R.string.import_err_space, need / 1e9, avail / 1e9));
            }

            dest.mkdirs();
            t0 = System.nanoTime();
            done = 0;
            for (Doc d : files) {
                if (cancelled) return new Result(false, ctx.getString(R.string.import_cancelled));
                File out = new File(dest, d.name);
                if (out.isFile() && d.size > 0 && out.length() == d.size) {
                    done += d.size;
                    tick(d.name);
                } else {
                    try (InputStream in = cr.openInputStream(DocumentsContract.buildDocumentUriUsingTree(tree, d.id))) {
                        if (in == null) throw new IOException("Cannot open " + d.name);
                        copyStream(in, out, d.name);
                    }
                }
                if (isElfTarget(d.name) && !isElf64X86_64(out)) {
                    out.delete();
                    return new Result(false, ctx.getString(R.string.import_err_not_elf, d.name));
                }
            }
            if (!installed(dest)) return new Result(false, ctx.getString(R.string.import_err_missing));
            return new Result(true, ctx.getString(R.string.import_done, files.size(), total / 1e9));
        } catch (Exception e) {
            return new Result(false, ctx.getString(R.string.import_failed,
                    e.getMessage() != null ? e.getMessage() : e.getClass().getSimpleName()));
        }
    }

    /* ---- SAF ZIP / ZIP64 Import (supports seekable FD or temp staging always cleaned in finally) ---- */
    private static final class ZEntry {
        String baseName;
        int method;
        long compSize, size, localOff;
    }

    private void readFully(FileChannel ch, long pos, ByteBuffer dst) throws IOException {
        while (dst.hasRemaining()) {
            int n = ch.read(dst, pos);
            if (n < 0) throw new IOException("unexpected EOF");
            pos += n;
        }
    }

    private List<ZEntry> readZipCentralDir(FileChannel ch) throws IOException {
        long fileSize = ch.size();
        if (fileSize < 22) throw new IOException("file too small");
        int tailLen = (int) Math.min(fileSize, 65557L);
        long tailOff = fileSize - tailLen;
        ByteBuffer tail = ByteBuffer.allocate(tailLen).order(ByteOrder.LITTLE_ENDIAN);
        readFully(ch, tailOff, tail);
        int eocd = -1;
        for (int i = tailLen - 22; i >= 0; i--) {
            if (tail.getInt(i) == 0x06054b50) { eocd = i; break; }
        }
        if (eocd < 0) throw new IOException("no ZIP EOCD");
        long cdEntries = tail.getShort(eocd + 10) & 0xFFFFL;
        long cdSize = tail.getInt(eocd + 12) & 0xFFFFFFFFL;
        long cdOff = tail.getInt(eocd + 16) & 0xFFFFFFFFL;
        long eocdFileOff = tailOff + eocd;
        if (eocdFileOff >= 20) {
            ByteBuffer loc = ByteBuffer.allocate(20).order(ByteOrder.LITTLE_ENDIAN);
            readFully(ch, eocdFileOff - 20, loc);
            if (loc.getInt(0) == 0x07064b50) {
                long z64Off = loc.getLong(8);
                ByteBuffer z64 = ByteBuffer.allocate(56).order(ByteOrder.LITTLE_ENDIAN);
                readFully(ch, z64Off, z64);
                if (z64.getInt(0) != 0x06064b50) throw new IOException("bad ZIP64 header");
                cdEntries = z64.getLong(32);
                cdSize = z64.getLong(40);
                cdOff = z64.getLong(48);
            }
        }
        if (cdSize <= 0 || cdSize > (64L << 20)) throw new IOException("central dir too large");
        ByteBuffer cd = ByteBuffer.allocate((int) cdSize).order(ByteOrder.LITTLE_ENDIAN);
        readFully(ch, cdOff, cd);

        // First pass: collect raw entries so we can locate prefix containing FieldsOfMistria
        List<String> rawNames = new ArrayList<>();
        List<ZEntry> rawEntries = new ArrayList<>();
        String detectedPrefix = "";

        int p = 0;
        for (long i = 0; i < cdEntries && p + 46 <= cd.capacity(); i++) {
            if (cd.getInt(p) != 0x02014b50) throw new IOException("bad central dir entry");
            int method = cd.getShort(p + 10) & 0xFFFF;
            long csz = cd.getInt(p + 20) & 0xFFFFFFFFL;
            long usz = cd.getInt(p + 24) & 0xFFFFFFFFL;
            int nlen = cd.getShort(p + 28) & 0xFFFF;
            int elen = cd.getShort(p + 30) & 0xFFFF;
            int clen = cd.getShort(p + 32) & 0xFFFF;
            long loff = cd.getInt(p + 42) & 0xFFFFFFFFL;
            byte[] nb = new byte[nlen];
            cd.position(p + 46);
            cd.get(nb);
            String name = new String(nb, StandardCharsets.UTF_8).replace('\\', '/');
            int ep = p + 46 + nlen, eend = ep + elen;
            while (ep + 4 <= eend) {
                int tag = cd.getShort(ep) & 0xFFFF;
                int sz = cd.getShort(ep + 2) & 0xFFFF;
                ep += 4;
                if (tag == 0x0001 && ep + sz <= eend) {
                    int q = ep;
                    if (usz == 0xFFFFFFFFL && q + 8 <= ep + sz) { usz = cd.getLong(q); q += 8; }
                    if (csz == 0xFFFFFFFFL && q + 8 <= ep + sz) { csz = cd.getLong(q); q += 8; }
                    if (loff == 0xFFFFFFFFL && q + 8 <= ep + sz) { loff = cd.getLong(q); }
                }
                ep += sz;
            }
            p += 46 + nlen + elen + clen;
            if (name.endsWith("/") || name.contains("..")) continue;
            if (name.equals("FieldsOfMistria") || name.endsWith("/FieldsOfMistria")) {
                int slash = name.lastIndexOf('/');
                detectedPrefix = (slash >= 0) ? name.substring(0, slash + 1) : "";
            }
            ZEntry ze = new ZEntry();
            ze.method = method; ze.compSize = csz; ze.size = usz; ze.localOff = loff;
            rawNames.add(name);
            rawEntries.add(ze);
        }

        List<ZEntry> out = new ArrayList<>();
        for (int i = 0; i < rawNames.size(); i++) {
            String n = rawNames.get(i);
            if (!detectedPrefix.isEmpty()) {
                if (!n.startsWith(detectedPrefix)) continue;
                n = n.substring(detectedPrefix.length());
            }
            // 1.0.9 ships separate audio banks. Only allow these exact relative paths.
            if (!WANTED_FILES.contains(n) &&
                    !n.equals("asset_packs.toml") &&
                    !n.equals("audio/Master.bank") &&
                    !n.equals("audio/Master.meta.toml") &&
                    !n.equals("audio/Master.strings.bank") &&
                    !n.equals("audio/Streamed.bank") &&
                    !n.equals("audio/Streamed.meta.toml")) continue;
            ZEntry ze = rawEntries.get(i);
            ze.baseName = n;
            out.add(ze);
        }
        return out;
    }

    private InputStream openEntryStream(final FileChannel ch, ZEntry e) throws IOException {
        ByteBuffer lh = ByteBuffer.allocate(30).order(ByteOrder.LITTLE_ENDIAN);
        readFully(ch, e.localOff, lh);
        if (lh.getInt(0) != 0x04034b50) throw new IOException("bad local header: " + e.baseName);
        int nlen = lh.getShort(26) & 0xFFFF;
        int elen = lh.getShort(28) & 0xFFFF;
        final long start = e.localOff + 30L + nlen + elen;
        InputStream bounded = new InputStream() {
            long pos = start, rem = e.compSize;
            @Override public int read() throws IOException {
                byte[] b = new byte[1];
                int n = read(b, 0, 1);
                return n < 0 ? -1 : (b[0] & 0xFF);
            }
            @Override public int read(byte[] b, int off, int len) throws IOException {
                if (len == 0) return 0;
                if (rem <= 0) return -1;
                int want = (int) Math.min(len, rem);
                ByteBuffer bb = ByteBuffer.wrap(b, off, want);
                int n = ch.read(bb, pos);
                if (n < 0) return -1;
                pos += n; rem -= n;
                return n;
            }
        };
        if (e.method == 0) return bounded;
        if (e.method == 8) {
            final Inflater inf = new Inflater(true);
            return new InflaterInputStream(bounded, inf, 65536) {
                @Override public void close() throws IOException {
                    try { super.close(); } finally { inf.end(); }
                }
            };
        }
        throw new IOException("unsupported ZIP method " + e.method + " for " + e.baseName);
    }

    Result importZip(Uri uri) {
        File staged = null;
        try {
            progress.update(ctx.getString(R.string.import_scanning), 0, 1, 0);
            try (ParcelFileDescriptor pfd = cr.openFileDescriptor(uri, "r")) {
                if (pfd != null) {
                    try (FileInputStream fis = new FileInputStream(pfd.getFileDescriptor())) {
                        FileChannel ch = fis.getChannel();
                        if (ch.size() > 22) {
                            return extractZipChannel(ch);
                        }
                    } catch (IOException ignored) {
                        // Non-seekable SAF pipe; fall back to cache staging below
                    }
                }
            } catch (Exception ignored) {}

            // Staging fallback for non-seekable providers (cleaned up unconditionally in finally)
            progress.update(ctx.getString(R.string.import_staging_zip), 0, 1, 0);
            staged = new File(ctx.getCacheDir(), "import-staging.zip");
            try (InputStream in = cr.openInputStream(uri);
                 OutputStream os = new FileOutputStream(staged)) {
                if (in == null) throw new IOException("Cannot open selected archive");
                int n;
                while ((n = in.read(buf)) > 0) {
                    if (cancelled) return new Result(false, ctx.getString(R.string.import_cancelled));
                    os.write(buf, 0, n);
                }
            }
            try (FileInputStream fis = new FileInputStream(staged)) {
                return extractZipChannel(fis.getChannel());
            }
        } catch (Exception e) {
            return new Result(false, ctx.getString(R.string.import_err_zip_invalid,
                    e.getMessage() != null ? e.getMessage() : e.getClass().getSimpleName()));
        } finally {
            if (staged != null && staged.exists()) staged.delete();
        }
    }

    private Result extractZipChannel(FileChannel ch) throws IOException {
        List<ZEntry> es = readZipCentralDir(ch);
        Set<String> found = new HashSet<>();
        for (ZEntry e : es) found.add(e.baseName);
        if (!found.containsAll(WANTED_FILES)) {
            return new Result(false, ctx.getString(R.string.import_err_missing));
        }

        Collections.sort(es, (a, b) -> Integer.compare(importPriority(a.baseName), importPriority(b.baseName)));

        total = 0;
        long need = 0;
        for (ZEntry e : es) {
            total += e.size;
            File out = new File(dest, e.baseName);
            if (!(out.isFile() && out.length() == e.size)) need += e.size;
        }
        long avail = freeBytes(dest);
        if (need > avail - (200L << 20)) {
            return new Result(false, ctx.getString(R.string.import_err_space, need / 1e9, avail / 1e9));
        }

        dest.mkdirs();
        t0 = System.nanoTime();
        done = 0;
        for (ZEntry e : es) {
            if (cancelled) return new Result(false, ctx.getString(R.string.import_cancelled));
            File out = new File(dest, e.baseName);
            if (out.isFile() && out.length() == e.size) {
                done += e.size;
                tick(e.baseName);
            } else {
                try (InputStream in = openEntryStream(ch, e)) {
                    copyStream(in, out, e.baseName);
                }
            }
            if (isElfTarget(e.baseName) && !isElf64X86_64(out)) {
                out.delete();
                return new Result(false, ctx.getString(R.string.import_err_not_elf, e.baseName));
            }
        }
        if (!installed(dest)) return new Result(false, ctx.getString(R.string.import_err_missing));
        return new Result(true, ctx.getString(R.string.import_done, es.size(), total / 1e9));
    }

    private void copyStream(InputStream in, File out, String name) throws IOException {
        File parent = out.getParentFile();
        if (parent != null) parent.mkdirs();
        File tmp = new File(parent, out.getName() + ".part");
        try (OutputStream os = new FileOutputStream(tmp)) {
            int n;
            while ((n = in.read(buf)) > 0) {
                if (cancelled) {
                    tmp.delete();
                    return;
                }
                os.write(buf, 0, n);
                done += n;
                tick(name);
            }
        } catch (IOException e) {
            tmp.delete();
            throw e;
        }
        if (out.exists()) out.delete();
        if (!tmp.renameTo(out)) {
            tmp.delete();
            throw new IOException("rename failed: " + out.getName());
        }
    }

    private void tick(String name) {
        long now = System.nanoTime();
        if (now - lastUi < 120_000_000L && done < total) return;
        lastUi = now;
        double sec = Math.max(0.05, (now - t0) / 1e9);
        progress.update(name, done, Math.max(1L, total), (long) (done / sec));
    }
}
