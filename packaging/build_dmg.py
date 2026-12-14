#!/usr/bin/env python3
"""
Build self-contained Friday.app and Friday.dmg macOS installer.

Produces:
  - dist/Friday.app (compiled arm64 Mach-O bundle, WebKit UI, global shortcuts, Python + ONNX models)
  - dist/Friday.dmg (compressed UDZO drag-to-Applications disk image)
"""

from __future__ import annotations

import argparse
import gc
import os
import plistlib
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "dist"
APP_DIR = DIST / "Friday.app"
DMG_PATH = DIST / "Friday.dmg"

SRC_PYTHON_FW = Path("/opt/homebrew/opt/python@3.14/Frameworks/Python.framework")
SRC_SITE_PACKAGES = ROOT / ".venv" / "lib" / "python3.14" / "site-packages"

APP_FILES = [
    "friday.py",
    "voxpilot.py",
    "menubar_app.py",
    "dashboard.py",
    "shortcuts.py",
    "model_manager.py",
    "stt_bridge.py",
    "tts_output.py",
    "memory_store.py",
    "start.sh",
    "hush_hook.sh",
    "setup_launchd.sh",
    "README.md",
]
CORE_DIRS = ["engines", "actions", "config"]


def _run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
    print("+", " ".join(str(x) for x in cmd))
    return subprocess.run([str(x) for x in cmd], check=True, text=True, **kwargs)


def generate_icns(out_icns: Path, tmp_dir: Path) -> None:
    """Render a native Hush-inspired Friday macOS squircle icon (.icns) via AppKit."""
    import AppKit
    import Foundation

    size = 1024
    rep = AppKit.NSBitmapImageRep.alloc().initWithBitmapDataPlanes_pixelsWide_pixelsHigh_bitsPerSample_samplesPerPixel_hasAlpha_isPlanar_colorSpaceName_bytesPerRow_bitsPerPixel_(
        None, size, size, 8, 4, True, False, AppKit.NSCalibratedRGBColorSpace, 0, 0
    )
    ctx = AppKit.NSGraphicsContext.graphicsContextWithBitmapImageRep_(rep)
    AppKit.NSGraphicsContext.saveGraphicsState()
    AppKit.NSGraphicsContext.setCurrentContext_(ctx)

    # Squircle tile inset cleanly to standard macOS Big Sur+ grid (824x824 centered)
    inset = 100.0
    card_rect = AppKit.NSMakeRect(inset, inset, size - 2 * inset, size - 2 * inset)
    squircle = AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(card_rect, 185.0, 185.0)

    c_top = AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(0.18, 0.15, 0.14, 1.0)
    c_bot = AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(0.08, 0.07, 0.065, 1.0)
    grad = AppKit.NSGradient.alloc().initWithStartingColor_endingColor_(c_top, c_bot)
    grad.drawInBezierPath_angle_(squircle, 270.0)

    AppKit.NSColor.colorWithCalibratedWhite_alpha_(1.0, 0.14).setStroke()
    squircle.setLineWidth_(6.0)
    squircle.stroke()

    # Warm ivory tactile keycap inner square holding bold crimson 'f' + live soundwave bars
    cap_rect = AppKit.NSMakeRect(232, 272, 560, 520)
    cap_path = AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(cap_rect, 118.0, 118.0)
    cap_top = AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(0.95, 0.92, 0.88, 1.0)
    cap_bot = AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(0.84, 0.80, 0.75, 1.0)
    cap_grad = AppKit.NSGradient.alloc().initWithStartingColor_endingColor_(cap_top, cap_bot)
    cap_grad.drawInBezierPath_angle_(cap_path, 270.0)

    # Inner dark crimson-obsidian key face
    inner_rect = AppKit.NSMakeRect(268, 324, 488, 434)
    inner_path = AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(inner_rect, 88.0, 88.0)
    inner_top = AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(0.58, 0.16, 0.14, 1.0)
    inner_bot = AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(0.40, 0.10, 0.09, 1.0)
    AppKit.NSGradient.alloc().initWithStartingColor_endingColor_(inner_top, inner_bot).drawInBezierPath_angle_(inner_path, 270.0)

    # Stylized lowercase 'f' keycap letterform
    para = AppKit.NSMutableParagraphStyle.alloc().init()
    para.setAlignment_(AppKit.NSTextAlignmentCenter)
    font = AppKit.NSFont.systemFontOfSize_weight_(305.0, AppKit.NSFontWeightBold)
    attrs = {
        AppKit.NSFontAttributeName: font,
        AppKit.NSForegroundColorAttributeName: AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(0.98, 0.95, 0.93, 1.0),
        AppKit.NSParagraphStyleAttributeName: para,
    }
    AppKit.NSString.stringWithString_("f").drawInRect_withAttributes_(
        AppKit.NSMakeRect(268, 355, 488, 365), attrs
    )

    # 5 warm-coral waveform bars beneath the keycap
    bar_heights = [46.0, 82.0, 108.0, 74.0, 44.0]
    bar_w = 24.0
    gap = 26.0
    total_w = len(bar_heights) * bar_w + (len(bar_heights) - 1) * gap
    start_x = (size - total_w) / 2.0
    bar_color = AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(0.90, 0.47, 0.38, 0.96)
    bar_color.setFill()
    for idx, bh in enumerate(bar_heights):
        bx = start_x + idx * (bar_w + gap)
        by = 192.0 - bh / 2.0
        bpath = AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
            AppKit.NSMakeRect(bx, by, bar_w, bh), bar_w / 2.0, bar_w / 2.0
        )
        bpath.fill()

    AppKit.NSGraphicsContext.restoreGraphicsState()

    base_png = tmp_dir / "icon_1024.png"
    png_bytes = rep.representationUsingType_properties_(AppKit.NSBitmapImageFileTypePNG, None)
    base_png.write_bytes(bytes(png_bytes))

    iconset = tmp_dir / "Friday.iconset"
    iconset.mkdir(parents=True, exist_ok=True)
    specs = [
        (16, "icon_16x16.png"),
        (32, "icon_16x16@2x.png"),
        (32, "icon_32x32.png"),
        (64, "icon_32x32@2x.png"),
        (128, "icon_128x128.png"),
        (256, "icon_128x128@2x.png"),
        (256, "icon_256x256.png"),
        (512, "icon_256x256@2x.png"),
        (512, "icon_512x512.png"),
    ]
    for px, fname in specs:
        _run(["sips", "-z", str(px), str(px), str(base_png), "--out", str(iconset / fname)], capture_output=True)
    shutil.copy2(base_png, iconset / "icon_512x512@2x.png")
    _run(["iconutil", "-c", "icns", str(iconset), "-o", str(out_icns)])


def compile_launcher(out_bin: Path, tmp_dir: Path) -> None:
    """Compile native arm64 Mach-O binary so TCC/Dock/Permissions belong cleanly to Friday.app."""
    launcher_m = tmp_dir / "launcher.m"
    launcher_m.write_text(
        r'''
#import <Cocoa/Cocoa.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/stat.h>

typedef int (*PyBytesMainFn)(int, char **);

int main(int argc, char *argv[]) {
    @autoreleasepool {
        NSString *bundlePath = [[NSBundle mainBundle] bundlePath];
        NSString *contentsDir = [bundlePath stringByAppendingPathComponent:@"Contents"];
        NSString *resAppDir = [contentsDir stringByAppendingPathComponent:@"Resources/app"];
        NSString *sitePkgs = [contentsDir stringByAppendingPathComponent:@"Resources/site-packages"];
        NSString *pyHome = [contentsDir stringByAppendingPathComponent:@"Frameworks/Python.framework/Versions/3.14"];
        NSString *pyLib = [pyHome stringByAppendingPathComponent:@"Python"];
        NSString *pyStdLib = [pyHome stringByAppendingPathComponent:@"lib/python3.14"];
        NSString *pyDynLoad = [pyStdLib stringByAppendingPathComponent:@"lib-dynload"];

        // Redirect stdio to ~/Library/Logs/Friday/bundle.log when launched headless from Finder
        if (!isatty(STDOUT_FILENO)) {
            NSString *logDir = [NSHomeDirectory() stringByAppendingPathComponent:@"Library/Logs/Friday"];
            [[NSFileManager defaultManager] createDirectoryAtPath:logDir withIntermediateDirectories:YES attributes:nil error:nil];
            NSString *logPath = [logDir stringByAppendingPathComponent:@"bundle.log"];
            freopen([logPath UTF8String], "a", stdout);
            freopen([logPath UTF8String], "a", stderr);
        }

        setenv("FRIDAY_APP_BUNDLE", "1", 1);
        setenv("FRIDAY_RESOURCES_DIR", [resAppDir UTF8String], 1);
        setenv("PYTHONHOME", [pyHome UTF8String], 1);
        setenv("PYTHONDONTWRITEBYTECODE", "1", 1);
        setenv("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YES", 1);

        NSString *pythonPath = [NSString stringWithFormat:@"%@:%@:%@:%@", resAppDir, pyStdLib, pyDynLoad, sitePkgs];
        setenv("PYTHONPATH", [pythonPath UTF8String], 1);

        chdir([resAppDir UTF8String]);

        void *handle = dlopen([pyLib UTF8String], RTLD_NOW | RTLD_GLOBAL);
        if (!handle) {
            fprintf(stderr, "Failed loading bundled Python: %s\n", dlerror());
            return 1;
        }
        PyBytesMainFn pyMain = (PyBytesMainFn)dlsym(handle, "Py_BytesMain");
        if (!pyMain) {
            fprintf(stderr, "Missing Py_BytesMain: %s\n", dlerror());
            return 1;
        }

        NSString *entryPy = [resAppDir stringByAppendingPathComponent:@"friday.py"];
        NSMutableArray<NSString *> *filteredArgs = [NSMutableArray array];
        BOOL hasModeFlag = NO;
        for (int i = 1; i < argc; i++) {
            NSString *arg = [NSString stringWithUTF8String:argv[i]];
            if ([arg hasPrefix:@"-psn_"]) continue; // Finder LaunchServices serial arg
            if ([arg isEqualToString:@"--health"] || [arg isEqualToString:@"--interactive"] ||
                [arg isEqualToString:@"-i"] || [arg isEqualToString:@"--list-actions"] ||
                [arg isEqualToString:@"--restore-hush"] || [arg isEqualToString:@"--menubar"] ||
                [arg isEqualToString:@"-m"] || [arg isEqualToString:@"--help"] ||
                [arg isEqualToString:@"-h"]) {
                hasModeFlag = YES;
            }
            [filteredArgs addObject:arg];
        }

        int extraCount = (int)[filteredArgs count];
        int pyArgc = 2 + extraCount + (hasModeFlag ? 0 : 1);
        char **pyArgv = (char **)calloc((size_t)(pyArgc + 1), sizeof(char *));
        pyArgv[0] = argv[0];
        pyArgv[1] = strdup([entryPy UTF8String]);
        int idx = 2;
        if (!hasModeFlag) {
            pyArgv[idx++] = strdup("--menubar");
        }
        for (NSString *arg in filteredArgs) {
            pyArgv[idx++] = strdup([arg UTF8String]);
        }
        pyArgv[idx] = NULL;
        return pyMain(pyArgc, pyArgv);
    }
}
'''
    )
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    _run([
        "clang", "-arch", "arm64", "-fobjc-arc", "-O2",
        "-framework", "Cocoa",
        "-o", str(out_bin), str(launcher_m),
    ])


def copy_python_and_relocate_dylibs(frameworks_dir: Path, site_pkgs_dest: Path) -> None:
    """Bundle Python 3.14 framework + site-packages cleanly and rewrite /opt/homebrew dylib links."""
    py_dest = frameworks_dir / "Python.framework" / "Versions" / "3.14"
    src_ver = SRC_PYTHON_FW / "Versions" / "3.14"
    if not src_ver.exists():
        raise FileNotFoundError(f"Missing Python.framework at {src_ver}")

    def _ignore_py(d: str, names: list[str]) -> set[str]:
        bad = {
            "__pycache__", "test", "tests", "idlelib", "tkinter",
            "turtledemo", "ensurepip", "pkgconfig", "_CodeSignature",
            "site-packages", "Python.app", "bin", "include", "share", "Headers",
        }
        return {n for n in names if n in bad or n.endswith(".pyc")}

    shutil.copytree(src_ver, py_dest, symlinks=True, ignore=_ignore_py)
    for p in list(py_dest.rglob("*")):
        if p.is_symlink() and not p.exists():
            p.unlink(missing_ok=True)
    ver_parent = frameworks_dir / "Python.framework" / "Versions"
    cur_link = ver_parent / "Current"
    if not cur_link.exists():
        cur_link.symlink_to("3.14")
    for top in ("Python", "Resources"):
        tl = frameworks_dir / "Python.framework" / top
        if not tl.exists() and (src_ver / top).exists():
            tl.symlink_to(f"Versions/Current/{top}")

    def _ignore_site(d: str, names: list[str]) -> set[str]:
        skip = {"__pycache__", "pip", "wheel", "_pytest", "pytest", "playwright"}
        return {n for n in names if n in skip or n.endswith(".pyc")}

    shutil.copytree(SRC_SITE_PACKAGES, site_pkgs_dest, symlinks=False, ignore=_ignore_site)

    # Set clean id on bundled Python binary
    bundled_py_bin = py_dest / "Python"
    if bundled_py_bin.exists():
        bundled_py_bin.chmod(0o755)
        subprocess.run(
            ["install_name_tool", "-id", "@executable_path/../Frameworks/Python.framework/Versions/3.14/Python", str(bundled_py_bin)],
            capture_output=True,
        )

    # Iteratively copy any /opt/homebrew/*.dylib dependencies and rewrite install names to @executable_path/../Frameworks/...
    copied_libs: dict[str, Path] = {}
    scanned: set[Path] = set()
    modified_machos: list[Path] = []

    def _inspect_macho(p: Path) -> list[str]:
        out = subprocess.run(["otool", "-L", str(p)], capture_output=True, text=True).stdout
        deps: list[str] = []
        for line in out.splitlines()[1:]:
            m = re.match(r"^\s+(/opt/homebrew/\S+)\s+\(", line)
            if m:
                deps.append(m.group(1))
        return deps

    while True:
        targets = [
            p for p in list(frameworks_dir.rglob("*")) + list(site_pkgs_dest.rglob("*"))
            if p.is_file() and not p.is_symlink() and p.suffix in (".so", ".dylib", "")
        ]
        new_added = False
        for t in targets:
            if t in scanned:
                continue
            # Quick Mach-O magic check (CF FA ED FE / CE FA ED FE / BE BA FE CA)
            try:
                head = t.read_bytes()[:4]
            except Exception:
                scanned.add(t)
                continue
            if head not in (b"\xcf\xfa\xed\xfe", b"\xce\xfa\xed\xfe", b"\xbe\xba\xfe\xca", b"\xca\xfe\xba\xbe"):
                scanned.add(t)
                continue
            scanned.add(t)

            deps = _inspect_macho(t)
            if not deps:
                continue
            t.chmod(0o755)
            for dep in deps:
                src_dep = Path(dep).resolve()
                bname = Path(dep).name
                dest_lib = frameworks_dir / bname
                if bname not in copied_libs and src_dep.exists():
                    shutil.copy2(src_dep, dest_lib)
                    dest_lib.chmod(0o755)
                    subprocess.run(
                        ["install_name_tool", "-id", f"@executable_path/../Frameworks/{bname}", str(dest_lib)],
                        capture_output=True,
                    )
                    copied_libs[bname] = dest_lib
                    new_added = True
                subprocess.run(
                    ["install_name_tool", "-change", dep, f"@executable_path/../Frameworks/{bname}", str(t)],
                    capture_output=True,
                )
            modified_machos.append(t)
        if not new_added:
            break

    # Re-sign modified .dylib/.so files so Apple Silicon never SIGKILLs invalidated wheels
    for m in list(copied_libs.values()) + modified_machos:
        subprocess.run(["codesign", "--force", "--sign", "-", str(m)], capture_output=True)

    print(f"Relocated {len(copied_libs)} Homebrew dylibs into Frameworks/: {sorted(copied_libs.keys())}")


def prune_and_thin_arm64(frameworks_dir: Path, site_pkgs_dest: Path, app_res: Path) -> None:
    """Losslessly strip Windows DLLs, unused locales/test files, and Intel x86_64 Mach-O slices."""
    # 1. Remove sample test wavs & docs from bundled models
    for junk in (
        app_res / "models" / "parakeet" / "test_wavs",
        app_res / "models" / "parakeet" / "README.md",
    ):
        if junk.is_dir():
            shutil.rmtree(junk, ignore_errors=True)
        elif junk.is_file():
            junk.unlink(missing_ok=True)

    # 2. Remove Windows DLLs and internal package test suites inside site-packages
    for p in list(site_pkgs_dest.rglob("*")):
        if p.is_file() and p.suffix.lower() in (".dll", ".exe", ".lib", ".pdb"):
            p.unlink(missing_ok=True)
        elif p.is_dir() and p.name in ("tests", "testing", "test"):
            shutil.rmtree(p, ignore_errors=True)

    # 3. Keep English + root locale data in babel (~34 MB saved; en-US/en-GB phonetic pipeline intact)
    babel_loc = site_pkgs_dest / "babel" / "locale-data"
    if babel_loc.is_dir():
        for dat in babel_loc.glob("*.dat"):
            if dat.name != "root.dat" and not dat.name.startswith("en"):
                dat.unlink(missing_ok=True)

    # 4. Keep English + core dictionaries in espeakng_loader (~10 MB saved; Kokoro lang="en-us" intact)
    espeak_data = site_pkgs_dest / "espeakng_loader" / "espeak-ng-data"
    if espeak_data.is_dir():
        for d in espeak_data.glob("*_dict"):
            if not d.name.startswith("en"):
                d.unlink(missing_ok=True)

    # 5. Thin universal2 (x86_64 + arm64) binaries to arm64-only cleanly via lipo
    thinned = 0
    for root in (frameworks_dir, site_pkgs_dest):
        for p in root.rglob("*"):
            if not p.is_file() or p.is_symlink() or p.suffix not in (".so", ".dylib", ""):
                continue
            try:
                head = p.read_bytes()[:4]
            except Exception:
                continue
            if head not in (b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca"):
                continue
            info = subprocess.run(["lipo", "-archs", str(p)], capture_output=True, text=True)
            archs = info.stdout.split()
            if "arm64" in archs and len(archs) > 1:
                tmp_thin = p.with_suffix(p.suffix + ".arm64tmp")
                res = subprocess.run(["lipo", str(p), "-thin", "arm64", "-output", str(tmp_thin)], capture_output=True)
                if res.returncode == 0 and tmp_thin.exists():
                    shutil.move(str(tmp_thin), str(p))
                    p.chmod(0o755)
                    subprocess.run(["codesign", "--force", "--sign", "-", str(p)], capture_output=True)
                    thinned += 1
                else:
                    tmp_thin.unlink(missing_ok=True)
    print(f"Thinned {thinned} universal binaries to arm64 and pruned unused locales/DLLs.")


def write_info_plist(plist_path: Path) -> None:
    info = {
        "CFBundleName": "Friday",
        "CFBundleDisplayName": "Friday",
        "CFBundleIdentifier": "com.binshad.friday",
        "CFBundleExecutable": "Friday",
        "CFBundleIconFile": "Friday",
        "CFBundlePackageType": "APPL",
        "CFBundleShortVersionString": "2.0.0",
        "CFBundleVersion": "2.0.0",
        "LSMinimumSystemVersion": "13.0",
        "NSHighResolutionCapable": True,
        "LSApplicationCategoryType": "public.app-category.productivity",
        "NSAppTransportSecurity": {"NSAllowsLocalNetworking": True},
        "NSMicrophoneUsageDescription": "Friday needs microphone access to listen for voice commands and run hands-free on pauses.",
        "NSAppleEventsUsageDescription": "Friday uses Apple Events to control apps, Notes, Mail, Calendar, Safari, and macOS actions.",
        "NSSystemAdministrationUsageDescription": "Friday may use macOS accessibility and window automation when requested.",
        "NSCalendarsUsageDescription": "Friday reads upcoming calendar events when you ask for your schedule or briefing.",
        "NSRemindersUsageDescription": "Friday creates Apple Reminders when you ask.",
    }
    plist_path.write_bytes(plistlib.dumps(info))


def build_all(bundle_models: bool = False) -> None:
    if DIST.exists():
        shutil.rmtree(DIST)
    DIST.mkdir(parents=True)

    tmp_dir = DIST / "_tmp"
    tmp_dir.mkdir(parents=True)
    try:
        contents = APP_DIR / "Contents"
        macos_dir = contents / "MacOS"
        res_dir = contents / "Resources"
        app_res = res_dir / "app"
        fw_dir = contents / "Frameworks"

        macos_dir.mkdir(parents=True)
        app_res.mkdir(parents=True)
        fw_dir.mkdir(parents=True)

        print("1. Generating Friday.icns...")
        generate_icns(res_dir / "Friday.icns", tmp_dir)

        print("2. Compiling native Friday arm64 Mach-O launcher...")
        compile_launcher(macos_dir / "Friday", tmp_dir)

        dirs_to_copy = list(CORE_DIRS) + (["models"] if bundle_models else [])
        print(f"3. Copying Friday source modules ({'with offline models' if bundle_models else 'slim GitHub release — models download on first launch'})...")
        for fname in APP_FILES:
            src = ROOT / fname
            if src.exists():
                shutil.copy2(src, app_res / fname)
        for dname in dirs_to_copy:
            src_d = ROOT / dname
            if src_d.exists():
                shutil.copytree(
                    src_d,
                    app_res / dname,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store"),
                )
        for sh_script in (app_res / "start.sh", app_res / "hush_hook.sh", app_res / "setup_launchd.sh"):
            if sh_script.exists():
                sh_script.chmod(0o755)

        print("4. Bundling Python.framework + site-packages, thinning arm64 & relocating dylibs...")
        copy_python_and_relocate_dylibs(fw_dir, res_dir / "site-packages")
        prune_and_thin_arm64(fw_dir, res_dir / "site-packages", app_res)

        print("5. Writing Info.plist & ad-hoc signing Friday.app...")
        write_info_plist(contents / "Info.plist")
        _run(["codesign", "--force", "--sign", "-", str(fw_dir / "Python.framework")])
        _run(["codesign", "--force", "--deep", "--sign", "-", str(APP_DIR)])
        _run(["codesign", "--verify", "--deep", "--strict", str(APP_DIR)])

        print("6. Building compressed Friday.dmg installer...")
        dmg_stage = tmp_dir / "dmg_root"
        dmg_stage.mkdir()
        _run(["ditto", str(APP_DIR), str(dmg_stage / "Friday.app")])
        (dmg_stage / "Applications").symlink_to("/Applications")
        gc.collect()
        ulmo_res = subprocess.run([
            "hdiutil", "create",
            "-volname", "Friday",
            "-srcfolder", str(dmg_stage),
            "-ov", "-format", "ULMO",
            str(DMG_PATH),
        ])
        if ulmo_res.returncode != 0:
            DMG_PATH.unlink(missing_ok=True)
            print("Warning: ULMO LZMA compression hit memory/resource limit; falling back to UDZO zlib-level=9...")
            _run([
                "hdiutil", "create",
                "-volname", "Friday",
                "-srcfolder", str(dmg_stage),
                "-ov", "-format", "UDZO",
                "-imagekey", "zlib-level=9",
                str(DMG_PATH),
            ])
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    print("\nBuilt successfully:")
    print(f"  App: {APP_DIR}")
    print(f"  DMG: {DMG_PATH} ({DMG_PATH.stat().st_size / (1024*1024):.1f} MB)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build Friday.app and Friday.dmg")
    parser.add_argument(
        "--bundle-models",
        action="store_true",
        help="Bundle 837 MB offline models inside the DMG (larger file; default downloads models on first launch for GitHub Releases)",
    )
    args = parser.parse_args()
    build_all(bundle_models=args.bundle_models)
