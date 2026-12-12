package ch.plum.fieldsofmistria;

import android.app.Activity;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.res.ColorStateList;
import android.graphics.Color;
import android.graphics.Typeface;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.util.TypedValue;
import android.view.View;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.RadioButton;
import android.widget.RadioGroup;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.FileReader;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.io.RandomAccessFile;
import java.nio.charset.StandardCharsets;
import java.text.SimpleDateFormat;
import java.util.Date;
import java.util.Locale;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;
import java.util.zip.ZipOutputStream;

/**
 * Bilingual (EN/DE) Launcher for Fields of Mistria Android Compatibility Port.
 * Handles SAF folder & ZIP/ZIP64 import, SD card volume selection, accessible saves
 * (Android/media/<pkg>/FieldsOfMistria + ZIP backup), graphics/FPS/touch settings,
 * JIT cache management, and 1-tap Copy Log + Export Log (GitHub).
 */
public class Launcher extends Activity {
    private static final int PICK_FOLDER = 1;
    private static final int PICK_ZIP = 2;
    private static final int EXPORT_LOG = 3;
    private static final int EXPORT_SAVES = 4;
    private static final int IMPORT_SAVES = 5;

    static final String PREFS = "fieldsofmistria";
    static final String PREF_RES_MODE = "res_mode";     // 0=720p, 1=900p, 2=native, 3=540p
    static final String PREF_FPS_CAP = "fps_cap";       // 60, 30, 0
    static final String PREF_TOUCH_MODE = "touch_mode"; // 0=Auto, 1=Always On, 2=Off

    private TextView status;
    private ProgressBar bar;
    private Button playBtn, importFolderBtn, importZipBtn, clearCacheBtn;
    private Button exportSavesBtn, importSavesBtn, copyLogBtn, exportLogBtn;
    private GameImporter importer;
    private final Handler ui = new Handler(Looper.getMainLooper());

    static File importDir(Context ctx) {
        File[] dirs = ctx.getExternalFilesDirs(null);
        File best = new File(ctx.getExternalFilesDir(null), "game");
        long bestFree = -1;
        if (dirs != null) {
            for (File d : dirs) {
                if (d == null) continue;
                File g = new File(d, "game");
                if (GameImporter.installed(g)) return g;
                try {
                    long free = GameImporter.freeBytes(d);
                    if (free > bestFree) {
                        bestFree = free;
                        best = g;
                    }
                } catch (Throwable ignored) {}
            }
        }
        return best;
    }

    static File gameDir(Context ctx) {
        File[] ext = ctx.getExternalFilesDirs(null);
        if (ext != null) {
            for (File d : ext) {
                if (d == null) continue;
                File g = new File(d, "game");
                if (GameImporter.installed(g)) return g;
            }
        }
        File[] obbs = ctx.getObbDirs();
        if (obbs != null) {
            for (File o : obbs) {
                if (o != null && GameImporter.installed(o)) return o;
            }
        }
        return importDir(ctx);
    }

    static File userDir(Context ctx) {
        File f = new File(ctx.getExternalFilesDir(null), "user");
        f.mkdirs();
        return f;
    }

    /** Accessible home dir for FieldsOfMistria/saves & settings.json (Android/media/<pkg>/ + .nomedia). */
    @SuppressWarnings("deprecation")
    static File homeDir(Context ctx) {
        try {
            File[] media = ctx.getExternalMediaDirs();
            if (media != null && media.length > 0 && media[0] != null) {
                File m = media[0];
                if (m.exists() || m.mkdirs()) {
                    File nomedia = new File(m, ".nomedia");
                    if (!nomedia.exists()) {
                        try { nomedia.createNewFile(); } catch (Throwable ignored) {}
                    }
                    return m;
                }
            }
        } catch (Throwable ignored) {}
        return userDir(ctx);
    }

    static File savesRoot(Context ctx) {
        return new File(homeDir(ctx), "FieldsOfMistria");
    }

    static long dirSizeBytes(File dir) {
        if (dir == null || !dir.exists()) return 0L;
        if (dir.isFile()) return dir.length();
        long sum = 0L;
        File[] fs = dir.listFiles();
        if (fs != null) {
            for (File f : fs) sum += dirSizeBytes(f);
        }
        return sum;
    }

    static void deleteRecursive(File f) {
        if (f == null || !f.exists()) return;
        if (f.isDirectory()) {
            File[] fs = f.listFiles();
            if (fs != null) for (File c : fs) deleteRecursive(c);
        }
        f.delete();
    }

    private int dp(int v) {
        return (int) TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v, getResources().getDisplayMetrics());
    }

    @Override protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        if (!isTaskRoot() && Intent.ACTION_MAIN.equals(getIntent().getAction())
                && getIntent().hasCategory(Intent.CATEGORY_LAUNCHER)) {
            finish();
            return;
        }
        importDir(this).mkdirs();
        userDir(this).mkdirs();
        homeDir(this).mkdirs();

        SharedPreferences prefs = getSharedPreferences(PREFS, MODE_PRIVATE);

        int bg = Color.rgb(24, 29, 36);
        int accent = Color.rgb(174, 214, 152);
        int textMain = Color.rgb(244, 240, 232);
        int textSub = Color.rgb(198, 206, 218);
        int textDim = Color.rgb(154, 166, 180);
        ColorStateList accentTint = ColorStateList.valueOf(accent);

        LinearLayout col = new LinearLayout(this);
        col.setOrientation(LinearLayout.VERTICAL);
        col.setPadding(dp(26), dp(28), dp(26), dp(28));
        col.setBackgroundColor(bg);

        TextView title = new TextView(this);
        title.setText(R.string.app_name);
        title.setTextColor(Color.rgb(252, 224, 148));
        title.setTextSize(TypedValue.COMPLEX_UNIT_SP, 28);
        title.setTypeface(Typeface.DEFAULT_BOLD);
        col.addView(title);

        TextView sub = new TextView(this);
        sub.setText(getString(MistriaActivity.hasBundledAot(this)
                ? R.string.launcher_subtitle_aot : R.string.launcher_subtitle, BuildConfig.VERSION_NAME));
        sub.setTextColor(textSub);
        sub.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13);
        sub.setPadding(0, dp(2), 0, dp(12));
        col.addView(sub);

        status = new TextView(this);
        status.setTextColor(textMain);
        status.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14);
        status.setPadding(0, 0, 0, dp(8));
        col.addView(status);

        bar = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
        bar.setMax(1000);
        bar.setVisibility(View.GONE);
        col.addView(bar, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(14)));

        // Action row: Play, Import Folder, Import ZIP
        LinearLayout actionRow = new LinearLayout(this);
        actionRow.setOrientation(LinearLayout.HORIZONTAL);
        actionRow.setPadding(0, dp(6), 0, 0);
        playBtn = new Button(this);
        playBtn.setText(R.string.btn_play);
        playBtn.setOnClickListener(v -> startGame());
        importFolderBtn = new Button(this);
        importFolderBtn.setText(R.string.btn_import_folder);
        importFolderBtn.setOnClickListener(v -> onImportFolderClick());
        importZipBtn = new Button(this);
        importZipBtn.setText(R.string.btn_import_zip);
        importZipBtn.setOnClickListener(v -> onImportZipClick());
        actionRow.addView(playBtn, weightedLp(1.0f, true));
        actionRow.addView(importFolderBtn, weightedLp(1.2f, true));
        actionRow.addView(importZipBtn, weightedLp(1.1f, false));
        col.addView(actionRow);

        // --- Graphics & Resolution ---
        col.addView(sectionHeader(R.string.section_graphics, accent));
        RadioGroup resGroup = new RadioGroup(this);
        resGroup.setOrientation(LinearLayout.VERTICAL);
        int[] resLabels = { R.string.res_720p, R.string.res_900p, R.string.res_native, R.string.res_540p };
        int curRes = prefs.getInt(PREF_RES_MODE, 0);
        for (int i = 0; i < resLabels.length; i++) {
            RadioButton rb = makeRadio(2000 + i, resLabels[i], textMain, accentTint);
            resGroup.addView(rb);
        }
        resGroup.check(2000 + Math.max(0, Math.min(3, curRes)));
        resGroup.setOnCheckedChangeListener((g, id) ->
                prefs.edit().putInt(PREF_RES_MODE, Math.max(0, Math.min(3, id - 2000))).apply());
        col.addView(resGroup);

        // --- FPS Limit ---
        col.addView(sectionHeader(R.string.section_fps, accent));
        RadioGroup fpsGroup = new RadioGroup(this);
        fpsGroup.setOrientation(LinearLayout.HORIZONTAL);
        int[] fpsValues = { 60, 30, 0 };
        int[] fpsLabels = { R.string.fps_60, R.string.fps_30, R.string.fps_uncapped };
        int curFps = prefs.getInt(PREF_FPS_CAP, 60);
        int fpsIdx = (curFps == 30) ? 1 : (curFps == 0 ? 2 : 0);
        for (int i = 0; i < fpsLabels.length; i++) {
            RadioButton rb = makeRadio(2100 + i, fpsLabels[i], textMain, accentTint);
            rb.setPadding(0, 0, dp(14), 0);
            fpsGroup.addView(rb);
        }
        fpsGroup.check(2100 + fpsIdx);
        fpsGroup.setOnCheckedChangeListener((g, id) -> {
            int idx = Math.max(0, Math.min(2, id - 2100));
            prefs.edit().putInt(PREF_FPS_CAP, fpsValues[idx]).apply();
        });
        col.addView(fpsGroup);

        // --- Touch Controls ---
        col.addView(sectionHeader(R.string.section_controls, accent));
        RadioGroup touchGroup = new RadioGroup(this);
        touchGroup.setOrientation(LinearLayout.VERTICAL);
        int[] touchLabels = { R.string.touch_auto, R.string.touch_on, R.string.touch_off };
        int curTouch = prefs.getInt(PREF_TOUCH_MODE, 0);
        for (int i = 0; i < touchLabels.length; i++) {
            touchGroup.addView(makeRadio(2200 + i, touchLabels[i], textMain, accentTint));
        }
        touchGroup.check(2200 + Math.max(0, Math.min(2, curTouch)));
        touchGroup.setOnCheckedChangeListener((g, id) ->
                prefs.edit().putInt(PREF_TOUCH_MODE, Math.max(0, Math.min(2, id - 2200))).apply());
        col.addView(touchGroup);

        // --- Saves & Cache ---
        col.addView(sectionHeader(R.string.section_saves_cache, accent));
        LinearLayout saveRow = new LinearLayout(this);
        saveRow.setOrientation(LinearLayout.HORIZONTAL);
        exportSavesBtn = new Button(this);
        exportSavesBtn.setText(R.string.btn_export_saves);
        exportSavesBtn.setOnClickListener(v -> startExportSaves());
        importSavesBtn = new Button(this);
        importSavesBtn.setText(R.string.btn_import_saves);
        importSavesBtn.setOnClickListener(v -> startImportSaves());
        clearCacheBtn = new Button(this);
        clearCacheBtn.setOnClickListener(v -> clearJitCache());
        saveRow.addView(exportSavesBtn, weightedLp(1.0f, true));
        saveRow.addView(importSavesBtn, weightedLp(1.0f, true));
        saveRow.addView(clearCacheBtn, weightedLp(1.0f, false));
        col.addView(saveRow);

        // --- Diagnostics & Logs ---
        col.addView(sectionHeader(R.string.section_diagnostics, accent));
        LinearLayout logRow = new LinearLayout(this);
        logRow.setOrientation(LinearLayout.HORIZONTAL);
        copyLogBtn = new Button(this);
        copyLogBtn.setText(R.string.btn_copy_log);
        copyLogBtn.setOnClickListener(v -> copyDiagnosticLog());
        exportLogBtn = new Button(this);
        exportLogBtn.setText(R.string.btn_export_log);
        exportLogBtn.setOnClickListener(v -> startExportLog());
        logRow.addView(copyLogBtn, weightedLp(1.0f, true));
        logRow.addView(exportLogBtn, weightedLp(1.3f, false));
        col.addView(logRow);

        TextView pathHint = new TextView(this);
        pathHint.setText(getString(R.string.hint_path,
                importDir(this).getAbsolutePath(), savesRoot(this).getAbsolutePath()));
        pathHint.setTextColor(textDim);
        pathHint.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
        pathHint.setPadding(0, dp(14), 0, dp(4));
        col.addView(pathHint);

        TextView ctrlHint = new TextView(this);
        ctrlHint.setText(R.string.hint_controls);
        ctrlHint.setTextColor(textDim);
        ctrlHint.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
        col.addView(ctrlHint);

        ScrollView sv = new ScrollView(this);
        sv.setBackgroundColor(bg);
        sv.addView(col);
        setContentView(sv);
        refreshState();
    }

    private LinearLayout.LayoutParams weightedLp(float w, boolean rightMargin) {
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, w);
        if (rightMargin) lp.setMargins(0, 0, dp(6), 0);
        return lp;
    }

    private RadioButton makeRadio(int id, int textRes, int color, ColorStateList tint) {
        RadioButton rb = new RadioButton(this);
        rb.setId(id);
        rb.setText(textRes);
        rb.setTextColor(color);
        rb.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14);
        rb.setButtonTintList(tint);
        return rb;
    }

    private TextView sectionHeader(int resId, int color) {
        TextView tv = new TextView(this);
        tv.setText(resId);
        tv.setTextColor(color);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15);
        tv.setTypeface(Typeface.DEFAULT_BOLD);
        tv.setPadding(0, dp(16), 0, dp(6));
        return tv;
    }

    @Override protected void onResume() {
        super.onResume();
        if (importer == null) refreshState();
    }

    private void refreshState() {
        File gd = gameDir(this);
        boolean ok = GameImporter.installed(gd);
        double cacheMb = dirSizeBytes(new File(userDir(this), "jit_cache")) / (1024.0 * 1024.0);
        playBtn.setEnabled(ok);
        clearCacheBtn.setText(getString(R.string.btn_clear_cache, cacheMb));
        status.setText(ok
                ? getString(R.string.status_ready, gd.getAbsolutePath(), cacheMb, savesRoot(this).getAbsolutePath())
                : getString(R.string.status_missing));
    }

    private void onImportFolderClick() {
        if (importer != null) {
            importer.cancel();
            return;
        }
        Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT_TREE);
        i.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
        startActivityForResult(i, PICK_FOLDER);
    }

    private void onImportZipClick() {
        if (importer != null) {
            importer.cancel();
            return;
        }
        Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        i.addCategory(Intent.CATEGORY_OPENABLE);
        i.setType("*/*");
        i.putExtra(Intent.EXTRA_MIME_TYPES, new String[] { "application/zip", "application/x-zip-compressed", "application/octet-stream" });
        i.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
        startActivityForResult(i, PICK_ZIP);
    }

    private void clearJitCache() {
        deleteRecursive(new File(userDir(this), "jit_cache"));
        Toast.makeText(this, R.string.msg_cache_cleared, Toast.LENGTH_SHORT).show();
        refreshState();
    }

    /* ---- Save Backup Export / Import (ZIP via SAF) ---- */
    private void startExportSaves() {
        File root = savesRoot(this);
        if (!root.isDirectory()) {
            Toast.makeText(this, R.string.msg_no_saves, Toast.LENGTH_SHORT).show();
            return;
        }
        String ts = new SimpleDateFormat("yyyyMMdd-HHmmss", Locale.US).format(new Date());
        Intent i = new Intent(Intent.ACTION_CREATE_DOCUMENT);
        i.addCategory(Intent.CATEGORY_OPENABLE);
        i.setType("application/zip");
        i.putExtra(Intent.EXTRA_TITLE, "fields-of-mistria-saves-" + ts + ".zip");
        startActivityForResult(i, EXPORT_SAVES);
    }

    private void startImportSaves() {
        Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        i.addCategory(Intent.CATEGORY_OPENABLE);
        i.setType("*/*");
        i.putExtra(Intent.EXTRA_MIME_TYPES, new String[] { "application/zip", "application/x-zip-compressed" });
        i.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
        startActivityForResult(i, IMPORT_SAVES);
    }

    private int zipDirRecursive(File base, File cur, String prefix, ZipOutputStream zos, byte[] buf) throws IOException {
        int count = 0;
        File[] fs = cur.listFiles();
        if (fs == null) return 0;
        for (File f : fs) {
            String rel = prefix.isEmpty() ? f.getName() : (prefix + "/" + f.getName());
            if (f.isDirectory()) {
                count += zipDirRecursive(base, f, rel, zos, buf);
            } else if (!"log.txt".equals(f.getName())) {
                zos.putNextEntry(new ZipEntry(rel));
                try (InputStream is = new FileInputStream(f)) {
                    int n;
                    while ((n = is.read(buf)) > 0) zos.write(buf, 0, n);
                }
                zos.closeEntry();
                count++;
            }
        }
        return count;
    }

    /* ---- Diagnostics & GitHub Log Export ---- */
    private static String probeGpuLabel() {
        try {
            File f = new File("/sys/class/kgsl/kgsl-3d0/gpu_model");
            if (f.isFile() && f.canRead()) {
                try (BufferedReader br = new BufferedReader(new FileReader(f))) {
                    String line = br.readLine();
                    if (line != null && !line.trim().isEmpty()) return line.trim();
                }
            }
        } catch (Throwable ignored) {}
        String soc = Build.VERSION.SDK_INT >= 31 ? Build.SOC_MODEL : "";
        return (soc != null && !soc.isEmpty()) ? (Build.HARDWARE + " (" + soc + ")") : Build.HARDWARE;
    }

    private String buildDiagnosticLog(boolean fullForExport) {
        SharedPreferences prefs = getSharedPreferences(PREFS, MODE_PRIVATE);
        int resMode = prefs.getInt(PREF_RES_MODE, 0);
        int fpsCap = prefs.getInt(PREF_FPS_CAP, 60);
        int touchMode = prefs.getInt(PREF_TOUCH_MODE, 0);
        String resStr = (resMode == 2) ? "Native" : (resMode == 1 ? "1600x900" : (resMode == 3 ? "960x540" : "1280x720"));
        String touchStr = (touchMode == 1) ? "AlwaysOn" : (touchMode == 2 ? "Off" : "Auto");
        double cacheMb = dirSizeBytes(new File(userDir(this), "jit_cache")) / (1024.0 * 1024.0);

        StringBuilder sb = new StringBuilder();
        sb.append("=== Fields of Mistria Android Diagnostic Header ===\n");
        sb.append("APK: v").append(BuildConfig.VERSION_NAME).append(" (code ").append(BuildConfig.VERSION_CODE)
          .append(", ").append(MistriaActivity.hasBundledAot(this) ? "ARM64 AOT + Lazy JIT" : "Clean-Room Lazy JIT").append(")\n");
        sb.append("Device: ").append(Build.MANUFACTURER).append(" ").append(Build.MODEL)
          .append(" (Android ").append(Build.VERSION.RELEASE).append(", API ").append(Build.VERSION.SDK_INT).append(")\n");
        sb.append("GPU: ").append(probeGpuLabel()).append(" | Renderer: OpenGL ES 3.0+ (EGL / glow #version 300 es)\n");
        sb.append("Settings: res=").append(resStr).append(" fps=").append(fpsCap == 0 ? "uncapped" : fpsCap)
          .append(" touch=").append(touchStr).append("\n");
        sb.append(String.format(Locale.US, "Data: installed=%s | jitCache=%.1f MB\n\n",
                GameImporter.installed(gameDir(this)), cacheMb));

        appendLogTail(sb, new File(userDir(this), "runtime.log"), "runtime.log",
                fullForExport ? (4L << 20) : (256L << 10));
        appendLogTail(sb, latestGameLog(userDir(this), savesRoot(this)), "FieldsOfMistria/log.txt",
                fullForExport ? (1L << 20) : (64L << 10));

        try {
            Process p = Runtime.getRuntime().exec(new String[] {
                "logcat", "-d", "-t", fullForExport ? "350" : "180",
                "-s", "fieldsofmistria:V", "Mistria:V", "SDL:V", "AndroidRuntime:E", "DEBUG:V"
            });
            try (BufferedReader br = new BufferedReader(new InputStreamReader(p.getInputStream(), StandardCharsets.UTF_8))) {
                sb.append("--- logcat ---\n");
                String line;
                while ((line = br.readLine()) != null) sb.append(line).append('\n');
            }
        } catch (Throwable ignored) {}
        return sb.toString();
    }

    // The guest libc can resolve HOME to userDir even when Android/media is available.
    private static File latestGameLog(File user, File saves) {
        File guest = new File(user, "FieldsOfMistria/log.txt");
        File media = new File(saves, "log.txt");
        if (guest.isFile() && guest.length() > 0 &&
                (!media.isFile() || media.length() == 0 || guest.lastModified() >= media.lastModified())) {
            return guest;
        }
        return media;
    }

    private static void appendLogTail(StringBuilder sb, File f, String label, long maxBytes) {
        if (f == null || !f.isFile() || f.length() == 0) return;
        try (RandomAccessFile raf = new RandomAccessFile(f, "r")) {
            long len = raf.length();
            long start = Math.max(0L, len - maxBytes);
            raf.seek(start);
            byte[] buf = new byte[(int) (len - start)];
            raf.readFully(buf);
            sb.append(start > 0 ? "--- " + label + " (tail) ---\n" : "--- " + label + " ---\n");
            for (String line : new String(buf, StandardCharsets.UTF_8).split("\n")) {
                if (line.contains("VirtualFree") || line.contains("DeleteCriticalSection")) continue;
                sb.append(line).append('\n');
            }
            sb.append('\n');
        } catch (Throwable ignored) {}
    }

    private void copyDiagnosticLog() {
        ClipboardManager cm = (ClipboardManager) getSystemService(Context.CLIPBOARD_SERVICE);
        if (cm != null) {
            cm.setPrimaryClip(ClipData.newPlainText("Fields of Mistria Log", buildDiagnosticLog(false)));
        }
        Toast.makeText(this, R.string.msg_log_copied, Toast.LENGTH_SHORT).show();
    }

    private void startExportLog() {
        String ts = new SimpleDateFormat("yyyyMMdd-HHmmss", Locale.US).format(new Date());
        Intent i = new Intent(Intent.ACTION_CREATE_DOCUMENT);
        i.addCategory(Intent.CATEGORY_OPENABLE);
        i.setType("text/plain");
        i.putExtra(Intent.EXTRA_TITLE, "fields-of-mistria-log-" + ts + ".txt");
        startActivityForResult(i, EXPORT_LOG);
    }

    @Override protected void onActivityResult(int req, int res, Intent data) {
        super.onActivityResult(req, res, data);
        if (res != RESULT_OK || data == null || data.getData() == null) return;
        Uri uri = data.getData();

        if (req == PICK_FOLDER) {
            startImport(uri, false);
        } else if (req == PICK_ZIP) {
            startImport(uri, true);
        } else if (req == EXPORT_LOG) {
            exportLogBtn.setEnabled(false);
            new Thread(() -> {
                String err = null;
                try (OutputStream os = getContentResolver().openOutputStream(uri)) {
                    if (os == null) throw new IOException("Cannot open output stream");
                    os.write(buildDiagnosticLog(true).getBytes(StandardCharsets.UTF_8));
                    os.flush();
                } catch (Throwable t) {
                    err = t.getMessage();
                }
                final String fErr = err;
                ui.post(() -> {
                    exportLogBtn.setEnabled(true);
                    Toast.makeText(this, fErr == null
                            ? getString(R.string.msg_log_exported)
                            : getString(R.string.err_log_export_failed, fErr), Toast.LENGTH_LONG).show();
                });
            }, "fom-log-export").start();
        } else if (req == EXPORT_SAVES) {
            new Thread(() -> {
                String err = null;
                int count = 0;
                try (OutputStream os = getContentResolver().openOutputStream(uri);
                     ZipOutputStream zos = new ZipOutputStream(os)) {
                    count = zipDirRecursive(savesRoot(this), savesRoot(this), "", zos, new byte[65536]);
                } catch (Throwable t) {
                    err = t.getMessage();
                }
                final String fErr = err;
                final int fCount = count;
                ui.post(() -> Toast.makeText(this, fErr == null
                        ? (fCount > 0 ? getString(R.string.msg_saves_exported, fCount) : getString(R.string.msg_no_saves))
                        : getString(R.string.err_saves_failed, fErr), Toast.LENGTH_LONG).show());
            }, "fom-saves-export").start();
        } else if (req == IMPORT_SAVES) {
            new Thread(() -> {
                String err = null;
                int count = 0;
                File root = savesRoot(this);
                root.mkdirs();
                byte[] buf = new byte[65536];
                try (InputStream is = getContentResolver().openInputStream(uri);
                     ZipInputStream zis = new ZipInputStream(is)) {
                    String canonRoot = root.getCanonicalPath() + File.separator;
                    ZipEntry ze;
                    while ((ze = zis.getNextEntry()) != null) {
                        if (ze.isDirectory()) continue;
                        String name = ze.getName().replace('\\', '/');
                        if (name.startsWith("FieldsOfMistria/")) name = name.substring("FieldsOfMistria/".length());
                        if (name.contains("..") || name.startsWith("/")) continue;
                        File out = new File(root, name);
                        if (!out.getCanonicalPath().startsWith(canonRoot)) continue;
                        File parent = out.getParentFile();
                        if (parent != null) parent.mkdirs();
                        try (OutputStream os = new FileOutputStream(out)) {
                            int n;
                            while ((n = zis.read(buf)) > 0) os.write(buf, 0, n);
                        }
                        count++;
                    }
                } catch (Throwable t) {
                    err = t.getMessage();
                }
                final String fErr = err;
                final int fCount = count;
                ui.post(() -> Toast.makeText(this, fErr == null
                        ? getString(R.string.msg_saves_imported, fCount)
                        : getString(R.string.err_saves_failed, fErr), Toast.LENGTH_LONG).show());
            }, "fom-saves-import").start();
        }
    }

    private void startImport(Uri uri, boolean isZip) {
        playBtn.setEnabled(false);
        importFolderBtn.setText(R.string.btn_cancel);
        importZipBtn.setEnabled(false);
        bar.setProgress(0);
        bar.setVisibility(View.VISIBLE);
        importer = new GameImporter(this, importDir(this), (label, done, total, bps) ->
                ui.post(() -> {
                    int pct = (int) Math.min(100L, (done * 100L) / Math.max(1L, total));
                    bar.setProgress((int) Math.min(1000L, (done * 1000L) / Math.max(1L, total)));
                    status.setText(getString(R.string.import_progress, label, pct, bps / 1e6));
                }));
        new Thread(() -> {
            GameImporter.Result r = isZip ? importer.importZip(uri) : importer.importTree(uri);
            ui.post(() -> {
                importer = null;
                bar.setVisibility(View.GONE);
                importFolderBtn.setText(R.string.btn_import_folder);
                importZipBtn.setEnabled(true);
                status.setText(r.message);
                playBtn.setEnabled(GameImporter.installed(gameDir(this)));
                if (r.ok) refreshState();
            });
        }, "fom-import").start();
    }

    private void startGame() {
        SharedPreferences prefs = getSharedPreferences(PREFS, MODE_PRIVATE);
        Intent i = new Intent(this, MistriaActivity.class);
        i.putExtra(PREF_RES_MODE, prefs.getInt(PREF_RES_MODE, 0));
        i.putExtra(PREF_FPS_CAP, prefs.getInt(PREF_FPS_CAP, 60));
        i.putExtra(PREF_TOUCH_MODE, prefs.getInt(PREF_TOUCH_MODE, 0));
        startActivity(i);
    }
}
