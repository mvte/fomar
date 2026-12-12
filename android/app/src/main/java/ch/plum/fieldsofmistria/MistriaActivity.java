package ch.plum.fieldsofmistria;

import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.res.AssetFileDescriptor;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.os.Bundle;
import android.util.Log;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.InputDevice;
import android.view.KeyEvent;
import android.view.MotionEvent;
import android.view.View;
import android.view.ViewGroup;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.RelativeLayout;
import android.widget.TextView;

import org.libsdl.app.SDLActivity;

import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;

/**
 * Runs Fields of Mistria via SDL3 3.4.8 + OpenGL ES 3.0+ + Clean-Room Cranelift ARM64 JIT/AOT.
 *
 * Touch design:
 * - Open screen area is NEVER swallowed: tapping anywhere outside overlay buttons delivers a direct
 *   mouse click to menus, dialogue boxes, and hotbar slots.
 * - Overlay buttons emit exact Fields of Mistria keyboard/wheel bindings so physical Bluetooth/USB
 *   controllers pass straight through SDL3 natively without conflict.
 * - Auto mode hides the touch overlay on real controller input (ignoring Xiaomi/POCO phantom sensors)
 *   and smoothly restores it on touchscreen tap.
 */
public class MistriaActivity extends SDLActivity {
    @Override protected org.libsdl.app.SDLSurface createSDLSurface(android.content.Context context) {
        return new org.libsdl.app.SDLSurface(context) {
            @Override public boolean onTouch(View view, MotionEvent event) {
                // SDL normalizes against the fixed buffer size, while Android
                // delivers finger coordinates in physical view pixels.
                float w = mWidth, h = mHeight;
                if (getWidth() > 0 && getHeight() > 0) {
                    mWidth = getWidth();
                    mHeight = getHeight();
                }
                try { return super.onTouch(view, event); }
                finally { mWidth = w; mHeight = h; }
            }
        };
    }

    // SDL3 USB HID scancodes matching Fields of Mistria default bindings
    private static final int SC_A = 4;
    private static final int SC_C = 6;       // Cast pinned spell
    private static final int SC_D = 7;
    private static final int SC_E = 8;       // Interact / Confirm
    private static final int SC_M = 16;      // Map
    private static final int SC_Q = 20;      // Secondary interact / Rotate
    private static final int SC_S = 22;
    private static final int SC_T = 23;      // Use / Charge tool
    private static final int SC_W = 26;
    private static final int SC_ESC = 41;    // Journal / Pause / Back
    private static final int SC_TAB = 43;    // Next toolbar row
    private static final int SC_SPACE = 44;  // Jump
    private static final int SC_LBRACKET = 47;
    private static final int SC_RBRACKET = 48;

    static native void nativeInjectKey(int scancode, boolean down);
    static native void nativeInjectWheel(int delta);
    static native void nativeInjectGamepadButton(int button, boolean down);
    static native void nativeInjectGamepadAxis(int axis, short value);

    private int resMode = 0;
    private int fpsCap = 60;
    private int touchMode = 0; // 0=Auto, 1=Always On, 2=Off
    private boolean touchOverlayVisible = false;
    private RelativeLayout touchOverlayRoot;
    private View stickKnob;
    private final boolean[] stickKeys = new boolean[4]; // W, A, S, D

    @Override protected String[] getLibraries() {
        return new String[] { "SDL3", "main" };
    }

    static boolean hasBundledAot(Context ctx) {
        try {
            String[] list = ctx.getAssets().list("aot");
            if (list != null) {
                for (String f : list) {
                    if (f != null && f.endsWith(".bin")) return true;
                }
            }
        } catch (Throwable ignored) {}
        return false;
    }

    static void seedBundledAotCache(Context ctx, File cacheDir) {
        if (ctx == null || cacheDir == null) return;
        try {
            String[] list = ctx.getAssets().list("aot");
            if (list == null || list.length == 0) return;
            if (!cacheDir.exists()) cacheDir.mkdirs();
            byte[] buf = new byte[262144];
            for (String name : list) {
                if (name == null || !name.endsWith(".bin")) continue;
                File out = new File(cacheDir, name);
                long assetLen = -1;
                try (AssetFileDescriptor afd = ctx.getAssets().openFd("aot/" + name)) {
                    assetLen = afd.getLength();
                } catch (Throwable ignored) {}
                if (out.exists() && assetLen > 0 && out.length() >= assetLen) continue;
                File tmp = new File(cacheDir, name + ".tmp");
                try (InputStream is = ctx.getAssets().open("aot/" + name);
                     FileOutputStream fos = new FileOutputStream(tmp)) {
                    int n;
                    while ((n = is.read(buf)) > 0) fos.write(buf, 0, n);
                }
                if (out.exists()) out.delete();
                if (tmp.renameTo(out)) {
                    Log.i("Mistria", "Seeded bundled ARM64 AOT code cache: " + out.getName());
                }
            }
        } catch (Throwable t) {
            Log.w("Mistria", "seedBundledAotCache failed: " + t);
        }
    }

    @Override protected String[] getArguments() {
        File userDir = Launcher.userDir(this);
        File homeDir = Launcher.homeDir(this);
        userDir.mkdirs();
        homeDir.mkdirs();
        seedBundledAotCache(this, new File(userDir, "jit_cache"));
        return new String[] {
            Launcher.gameDir(this).getAbsolutePath(),
            userDir.getAbsolutePath(),
            homeDir.getAbsolutePath()
        };
    }

    private int dp(int v) {
        return (int) TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v, getResources().getDisplayMetrics());
    }

    @Override protected void onCreate(Bundle savedInstanceState) {
        SharedPreferences prefs = getSharedPreferences(Launcher.PREFS, MODE_PRIVATE);
        resMode = getIntent() != null && getIntent().hasExtra(Launcher.PREF_RES_MODE)
                ? getIntent().getIntExtra(Launcher.PREF_RES_MODE, 0)
                : prefs.getInt(Launcher.PREF_RES_MODE, 0);
        fpsCap = getIntent() != null && getIntent().hasExtra(Launcher.PREF_FPS_CAP)
                ? getIntent().getIntExtra(Launcher.PREF_FPS_CAP, 60)
                : prefs.getInt(Launcher.PREF_FPS_CAP, 60);
        touchMode = getIntent() != null && getIntent().hasExtra(Launcher.PREF_TOUCH_MODE)
                ? getIntent().getIntExtra(Launcher.PREF_TOUCH_MODE, 0)
                : prefs.getInt(Launcher.PREF_TOUCH_MODE, 0);

        super.onCreate(savedInstanceState);

        if (fpsCap > 0) {
            nativeSetenv("FOM_FPS_CAP", String.valueOf(fpsCap));
        }

        // Fixed surface geometry (multiples of 16) unless Native display resolution is selected
        int rw = 0, rh = 0;
        if (resMode == 0) { rw = 1280; rh = 720; }
        else if (resMode == 1) { rw = 1600; rh = 900; }
        else if (resMode == 3) { rw = 960; rh = 540; }

        if (rw > 0 && rh > 0) {
            nativeSetenv("FOM_RES_W", String.valueOf(rw));
            nativeSetenv("FOM_RES_H", String.valueOf(rh));
            if (mSurface != null) {
                Log.i("Mistria", "Fixed render surface " + rw + "x" + rh);
                mSurface.setLayoutParams(new RelativeLayout.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));
                mSurface.getHolder().setFixedSize(rw, rh);
            }
        }

        if (touchMode != 2) {
            installTouchOverlay();
        }
    }

    // SDL may suspend the guest before it can poll a background event.
    private static native void nativeSetAudioPaused(boolean paused);

    @Override protected void onPause() {
        if (!mBrokenLibraries) nativeSetAudioPaused(true);
        super.onPause();
    }

    @Override protected void onResume() {
        super.onResume();
        if (!mBrokenLibraries) nativeSetAudioPaused(false);
    }

    @Override protected void onDestroy() {
        super.onDestroy();
        if (isFinishing()) {
            System.exit(0);
        }
    }

    private void installTouchOverlay() {
        if (mLayout == null) return;

        // Root layout has NO touch listener so open-screen taps pass cleanly through to SDLSurface!
        touchOverlayRoot = new RelativeLayout(this);
        RelativeLayout.LayoutParams rootLp = new RelativeLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT);

        // Left virtual thumbstick -> WASD
        int padSz = dp(132);
        FrameLayout stick = new FrameLayout(this);
        GradientDrawable ring = new GradientDrawable();
        ring.setShape(GradientDrawable.OVAL);
        ring.setColor(Color.argb(65, 24, 32, 38));
        ring.setStroke(dp(2), Color.argb(145, 174, 214, 152));
        stick.setBackground(ring);

        final View knob = new View(this);
        stickKnob = knob;
        int knobSz = dp(48);
        GradientDrawable kd = new GradientDrawable();
        kd.setShape(GradientDrawable.OVAL);
        kd.setColor(Color.argb(160, 252, 224, 148));
        knob.setBackground(kd);
        stick.addView(knob, new FrameLayout.LayoutParams(knobSz, knobSz, Gravity.CENTER));

        stick.setOnTouchListener((v, ev) -> {
            int act = ev.getActionMasked();
            float cx = v.getWidth() * 0.5f, cy = v.getHeight() * 0.5f;
            float maxR = Math.max(1f, (v.getWidth() - knobSz) * 0.5f);
            if (act == MotionEvent.ACTION_UP || act == MotionEvent.ACTION_CANCEL) {
                knob.setTranslationX(0f);
                knob.setTranslationY(0f);
                updateStick(0f, 0f);
                return true;
            }
            float dx = ev.getX() - cx, dy = ev.getY() - cy;
            float dist = (float) Math.hypot(dx, dy);
            if (dist > maxR) { dx = dx * maxR / dist; dy = dy * maxR / dist; }
            knob.setTranslationX(dx);
            knob.setTranslationY(dy);
            updateStick(dx / maxR, dy / maxR);
            return true;
        });

        RelativeLayout.LayoutParams slp = new RelativeLayout.LayoutParams(padSz, padSz);
        slp.addRule(RelativeLayout.ALIGN_PARENT_LEFT);
        slp.addRule(RelativeLayout.ALIGN_PARENT_BOTTOM);
        slp.leftMargin = dp(22);
        slp.bottomMargin = dp(22);
        touchOverlayRoot.addView(stick, slp);

        // Top-right utility strip: < (Hotbar/Tab prev), > (Hotbar/Tab next), ROW (Tab), MAP (M), MENU (Esc)
        LinearLayout topRow = new LinearLayout(this);
        topRow.setOrientation(LinearLayout.HORIZONTAL);
        topRow.addView(makeWheelAndKeyBtn(R.string.touch_prev, -1, SC_LBRACKET));
        topRow.addView(makeWheelAndKeyBtn(R.string.touch_next, +1, SC_RBRACKET));
        topRow.addView(makeKeyBtn(R.string.touch_row, SC_TAB));
        topRow.addView(makeKeyBtn(R.string.touch_map, SC_M));
        topRow.addView(makeKeyBtn(R.string.touch_menu, SC_ESC));
        RelativeLayout.LayoutParams tlp = new RelativeLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        tlp.addRule(RelativeLayout.ALIGN_PARENT_RIGHT);
        tlp.addRule(RelativeLayout.ALIGN_PARENT_TOP);
        tlp.topMargin = dp(12);
        tlp.rightMargin = dp(12);
        touchOverlayRoot.addView(topRow, tlp);

        // Bottom-right cozy RPG action cluster:
        // Row 1: SPL (C), ALT (Q)
        // Row 2: USE (T), ACT (E), JMP (Space)
        LinearLayout botCol = new LinearLayout(this);
        botCol.setOrientation(LinearLayout.VERTICAL);

        LinearLayout r1 = new LinearLayout(this);
        r1.setOrientation(LinearLayout.HORIZONTAL);
        r1.setGravity(Gravity.END);
        r1.addView(makeKeyBtn(R.string.touch_spell, SC_C));
        r1.addView(makeKeyBtn(R.string.touch_alt, SC_Q));

        LinearLayout r2 = new LinearLayout(this);
        r2.setOrientation(LinearLayout.HORIZONTAL);
        r2.addView(makeKeyBtn(R.string.touch_use, SC_T));
        r2.addView(makeKeyBtn(R.string.touch_act, SC_E));
        r2.addView(makeKeyBtn(R.string.touch_jump, SC_SPACE));

        botCol.addView(r1);
        botCol.addView(r2);

        RelativeLayout.LayoutParams blp = new RelativeLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        blp.addRule(RelativeLayout.ALIGN_PARENT_RIGHT);
        blp.addRule(RelativeLayout.ALIGN_PARENT_BOTTOM);
        blp.rightMargin = dp(16);
        blp.bottomMargin = dp(16);
        touchOverlayRoot.addView(botCol, blp);

        mLayout.addView(touchOverlayRoot, rootLp);
        touchOverlayVisible = true;
    }

    private void setTouchOverlayVisible(boolean visible) {
        if (touchMode == 2 || touchOverlayRoot == null || touchOverlayVisible == visible) return;
        touchOverlayVisible = visible;
        if (!visible) {
            updateStick(0f, 0f);
            if (stickKnob != null) {
                stickKnob.setTranslationX(0f);
                stickKnob.setTranslationY(0f);
            }
            touchOverlayRoot.animate().cancel();
            touchOverlayRoot.setVisibility(View.GONE);
            touchOverlayRoot.setAlpha(0f);
        } else {
            touchOverlayRoot.setVisibility(View.VISIBLE);
            touchOverlayRoot.animate().cancel();
            touchOverlayRoot.animate().alpha(1f).setDuration(150).start();
        }
    }

    private static boolean isControllerKeyEvent(KeyEvent ev) {
        int kc = ev.getKeyCode();
        if (kc == KeyEvent.KEYCODE_VOLUME_UP || kc == KeyEvent.KEYCODE_VOLUME_DOWN
                || kc == KeyEvent.KEYCODE_VOLUME_MUTE || kc == KeyEvent.KEYCODE_POWER
                || kc == KeyEvent.KEYCODE_BACK) {
            return false;
        }
        if (KeyEvent.isGamepadButton(kc)) return true;
        int src = ev.getSource();
        if ((src & (InputDevice.SOURCE_GAMEPAD | InputDevice.SOURCE_JOYSTICK)) != 0) return true;
        if ((src & InputDevice.SOURCE_DPAD) != 0
                && (kc == KeyEvent.KEYCODE_DPAD_UP || kc == KeyEvent.KEYCODE_DPAD_DOWN
                || kc == KeyEvent.KEYCODE_DPAD_LEFT || kc == KeyEvent.KEYCODE_DPAD_RIGHT
                || kc == KeyEvent.KEYCODE_DPAD_CENTER)) {
            return true;
        }
        return false;
    }

    private static boolean hasActiveJoystickAxis(MotionEvent ev) {
        final float dz = 0.25f;
        return Math.abs(ev.getAxisValue(MotionEvent.AXIS_X)) > dz
                || Math.abs(ev.getAxisValue(MotionEvent.AXIS_Y)) > dz
                || Math.abs(ev.getAxisValue(MotionEvent.AXIS_Z)) > dz
                || Math.abs(ev.getAxisValue(MotionEvent.AXIS_RZ)) > dz
                || Math.abs(ev.getAxisValue(MotionEvent.AXIS_LTRIGGER)) > dz
                || Math.abs(ev.getAxisValue(MotionEvent.AXIS_RTRIGGER)) > dz
                || Math.abs(ev.getAxisValue(MotionEvent.AXIS_BRAKE)) > dz
                || Math.abs(ev.getAxisValue(MotionEvent.AXIS_GAS)) > dz
                || Math.abs(ev.getAxisValue(MotionEvent.AXIS_HAT_X)) > dz
                || Math.abs(ev.getAxisValue(MotionEvent.AXIS_HAT_Y)) > dz;
    }

    @Override public boolean dispatchKeyEvent(KeyEvent event) {
        if (touchMode == 0 && touchOverlayVisible && isControllerKeyEvent(event)) {
            setTouchOverlayVisible(false);
        }
        return super.dispatchKeyEvent(event);
    }

    @Override public boolean dispatchGenericMotionEvent(MotionEvent event) {
        if (touchMode == 0 && touchOverlayVisible
                && (event.getSource() & InputDevice.SOURCE_JOYSTICK) != 0
                && event.getAction() == MotionEvent.ACTION_MOVE
                && hasActiveJoystickAxis(event)) {
            setTouchOverlayVisible(false);
        }
        return super.dispatchGenericMotionEvent(event);
    }

    @Override public boolean dispatchTouchEvent(MotionEvent ev) {
        if (touchMode == 0 && !touchOverlayVisible
                && ev.getActionMasked() == MotionEvent.ACTION_DOWN
                && (ev.getSource() & InputDevice.SOURCE_TOUCHSCREEN) != 0) {
            setTouchOverlayVisible(true);
        }
        return super.dispatchTouchEvent(ev);
    }

    private void updateStick(float nx, float ny) {
        setStickKey(0, SC_W, ny < -0.28f);
        setStickKey(1, SC_A, nx < -0.28f);
        setStickKey(2, SC_S, ny > 0.28f);
        setStickKey(3, SC_D, nx > 0.28f);
    }

    private void setStickKey(int idx, int sc, boolean down) {
        if (stickKeys[idx] != down) {
            stickKeys[idx] = down;
            safeKey(sc, down);
        }
    }

    private TextView makeKeyBtn(int labelRes, final int scancode) {
        TextView tv = makeBtnView(labelRes);
        tv.setOnTouchListener((v, ev) -> {
            int a = ev.getActionMasked();
            if (a == MotionEvent.ACTION_DOWN) {
                v.setAlpha(1.0f);
                safeKey(scancode, true);
                return true;
            } else if (a == MotionEvent.ACTION_UP || a == MotionEvent.ACTION_CANCEL) {
                v.setAlpha(0.75f);
                safeKey(scancode, false);
                return true;
            }
            return false;
        });
        return tv;
    }

    private TextView makeWheelAndKeyBtn(int labelRes, final int wheelDelta, final int scancode) {
        TextView tv = makeBtnView(labelRes);
        tv.setOnTouchListener((v, ev) -> {
            int a = ev.getActionMasked();
            if (a == MotionEvent.ACTION_DOWN) {
                v.setAlpha(1.0f);
                safeWheel(wheelDelta);
                safeKey(scancode, true);
                return true;
            } else if (a == MotionEvent.ACTION_UP || a == MotionEvent.ACTION_CANCEL) {
                v.setAlpha(0.75f);
                safeKey(scancode, false);
                return true;
            }
            return false;
        });
        return tv;
    }

    private TextView makeBtnView(int labelRes) {
        TextView tv = new TextView(this);
        tv.setText(labelRes);
        tv.setTextColor(Color.rgb(252, 240, 212));
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        tv.setTypeface(Typeface.DEFAULT_BOLD);
        tv.setGravity(Gravity.CENTER);
        tv.setAlpha(0.75f);
        GradientDrawable d = new GradientDrawable();
        d.setColor(Color.argb(150, 26, 36, 44));
        d.setCornerRadius(dp(12));
        d.setStroke(dp(1), Color.argb(155, 174, 214, 152));
        tv.setBackground(d);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(dp(54), dp(42));
        lp.setMargins(dp(4), dp(4), dp(4), dp(4));
        tv.setLayoutParams(lp);
        return tv;
    }

    private void safeKey(int sc, boolean down) {
        try { nativeInjectKey(sc, down); } catch (Throwable ignored) {}
    }

    private void safeWheel(int delta) {
        try { nativeInjectWheel(delta); } catch (Throwable ignored) {}
    }
}
