use std::{
    collections::BTreeMap,
    ffi::OsString,
    mem::size_of,
    os::windows::ffi::OsStringExt,
    path::PathBuf,
    time::{Duration, Instant},
};

use anyhow::{Result, ensure};
use windows::{
    Win32::{
        Foundation::{COLORREF, HINSTANCE, HWND, LPARAM, LRESULT, RECT, SIZE, WPARAM},
        Graphics::Gdi::*,
        System::LibraryLoader::GetModuleHandleW,
        UI::{Controls::Dialogs::*, HiDpi::*, Input::KeyboardAndMouse::*, WindowsAndMessaging::*},
    },
    core::{PWSTR, w},
};

use crate::{capture::Monitor, vision::Detection};

const KEY: COLORREF = COLORREF(0x000000);
const EDGE: COLORREF = COLORREF(0x80ff35);
const DARK: COLORREF = COLORREF(0x241611);
const Z_ORDER_INTERVAL: Duration = Duration::from_millis(50);

pub fn set_dpi() {
    // Set before creating any HWND, including the optional file dialog.
    unsafe {
        let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    }
}

pub fn select_model() -> Result<Option<PathBuf>> {
    let mut buffer = vec![0u16; 32768];
    let mut dialog = OPENFILENAMEW {
        lStructSize: size_of::<OPENFILENAMEW>() as u32,
        lpstrFile: PWSTR(buffer.as_mut_ptr()),
        nMaxFile: buffer.len() as u32,
        lpstrTitle: w!("选择 YOLO 检测模型（仅打开可信的 .pt 文件）"),
        lpstrFilter: w!("YOLO 检测模型\0*.onnx;*.pt\0ONNX\0*.onnx\0PyTorch\0*.pt\0\0"),
        Flags: OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR | OFN_EXPLORER,
        ..Default::default()
    };
    unsafe {
        if !GetOpenFileNameW(&mut dialog).as_bool() {
            let error = CommDlgExtendedError().0;
            ensure!(error == 0, "打开模型选择窗口失败 {error}");
            return Ok(None);
        }
    }
    let end = buffer.iter().position(|v| *v == 0).unwrap_or(buffer.len());
    Ok(Some(OsString::from_wide(&buffer[..end]).into()))
}

unsafe extern "system" fn window_proc(hwnd: HWND, msg: u32, w: WPARAM, l: LPARAM) -> LRESULT {
    match msg {
        WM_NCHITTEST => LRESULT(HTTRANSPARENT as isize),
        WM_MOUSEACTIVATE => LRESULT(MA_NOACTIVATE as isize),
        WM_CLOSE | WM_DISPLAYCHANGE => {
            unsafe {
                PostQuitMessage(0);
            }
            LRESULT(0)
        }
        _ => unsafe { DefWindowProcW(hwnd, msg, w, l) },
    }
}

fn visible_windows_above(hwnd: HWND) -> impl Iterator<Item = HWND> {
    // Hidden system windows can stay above even a topmost application. Bound
    // the walk in case another thread changes the Z order while we check it.
    std::iter::successors(Some(hwnd), |&w| unsafe { GetWindow(w, GW_HWNDPREV).ok() })
        .skip(1)
        .take(128)
        .filter(|&w| unsafe { IsWindowVisible(w).as_bool() && !IsIconic(w).as_bool() })
}

pub struct Overlay {
    hwnd: HWND,
    font: HFONT,
    width: i32,
    thickness: i32,
    dirty: Vec<RECT>,
    previous: Vec<Detection>,
    next_z_check: Instant,
    pub paused: bool,
}

impl Overlay {
    pub fn new(monitor: Monitor) -> Result<Self> {
        unsafe {
            let instance: HINSTANCE = GetModuleHandleW(None)?.into();
            let class = WNDCLASSW {
                hInstance: instance,
                lpfnWndProc: Some(window_proc),
                lpszClassName: w!("YoloRustOverlay"),
                ..Default::default()
            };
            ensure!(RegisterClassW(&class) != 0, "注册覆盖窗口失败");
            let width = monitor.size.w as i32;
            let height = monitor.size.h as i32;
            let hwnd = CreateWindowExW(
                WS_EX_LAYERED
                    | WS_EX_TOOLWINDOW
                    | WS_EX_TOPMOST
                    | WS_EX_NOACTIVATE
                    | WS_EX_TRANSPARENT,
                class.lpszClassName,
                w!("YOLO Rust Overlay"),
                WS_POPUP,
                monitor.rect.left,
                monitor.rect.top,
                width,
                height,
                None,
                None,
                Some(instance),
                None,
            )?;
            let dpi = GetDpiForWindow(hwnd).max(96) as i32;
            let font = CreateFontW(
                -14 * dpi / 96,
                0,
                0,
                0,
                600,
                0,
                0,
                0,
                DEFAULT_CHARSET,
                OUT_DEFAULT_PRECIS,
                CLIP_DEFAULT_PRECIS,
                ANTIALIASED_QUALITY,
                0,
                w!("Microsoft YaHei UI"),
            );
            let mut overlay = Self {
                hwnd,
                font,
                width,
                thickness: (2 * dpi / 96).max(2),
                dirty: vec![],
                previous: vec![],
                next_z_check: Instant::now(),
                paused: false,
            };
            SetLayeredWindowAttributes(hwnd, KEY, 255, LWA_COLORKEY)?;
            if let Err(e) = SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE) {
                eprintln!("当前系统无法从截图中排除覆盖层，可能重复识别。{e}");
            }
            let dc = GetDC(Some(hwnd));
            ensure!(!dc.is_invalid(), "无法创建覆盖层画布");
            fill(
                dc,
                RECT {
                    left: 0,
                    top: 0,
                    right: width,
                    bottom: height,
                },
                KEY,
            );
            ReleaseDC(Some(hwnd), dc);
            overlay.ensure_topmost()?;
            for (id, key) in [(8, VK_F8), (10, VK_F10)] {
                if let Err(e) = RegisterHotKey(Some(hwnd), id, MOD_NOREPEAT, key.0 as u32) {
                    eprintln!("F{id} 热键已被占用，可从 GUI 停止或按 Ctrl+C 退出。{e}");
                }
            }
            Ok(overlay)
        }
    }

    fn ensure_topmost(&mut self) -> Result<()> {
        unsafe {
            if !IsWindowVisible(self.hwnd).as_bool()
                || visible_windows_above(self.hwnd).next().is_some()
            {
                SetWindowPos(
                    self.hwnd,
                    Some(HWND_TOPMOST),
                    0,
                    0,
                    0,
                    0,
                    SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_NOOWNERZORDER | SWP_SHOWWINDOW,
                )?;
            }
        }
        self.next_z_check = Instant::now() + Z_ORDER_INTERVAL;
        Ok(())
    }

    pub fn pump(&mut self, names: &BTreeMap<usize, String>) -> Result<bool> {
        let mut msg = MSG::default();
        unsafe {
            while PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE).as_bool() {
                match msg.message {
                    WM_QUIT => return Ok(false),
                    WM_HOTKEY if msg.wParam.0 == 10 => return Ok(false),
                    WM_PAINT if msg.hwnd == self.hwnd => {
                        // Repaint exposed pixels even when DXGI has no new desktop frame.
                        let mut ps = PAINTSTRUCT::default();
                        let dc = BeginPaint(self.hwnd, &mut ps);
                        ensure!(!dc.is_invalid(), "无法重绘覆盖层");
                        fill(dc, ps.rcPaint, KEY);
                        self.paint(dc, names);
                        EndPaint(self.hwnd, &ps).ok()?;
                    }
                    WM_HOTKEY if msg.wParam.0 == 8 => {
                        self.paused = !self.paused;
                        println!(
                            "{}",
                            if self.paused {
                                "已暂停"
                            } else {
                                "继续检测"
                            }
                        );
                    }
                    _ => {
                        DispatchMessageW(&msg);
                    }
                }
            }
        }
        // Another topmost window can be raised after ours. Check independently
        // of inference and the FPS limit, including while the desktop is idle.
        if !self.previous.is_empty() && Instant::now() >= self.next_z_check {
            self.ensure_topmost()?;
        }
        Ok(true)
    }

    pub fn draw(&mut self, boxes: &[Detection], names: &BTreeMap<usize, String>) -> Result<()> {
        if boxes == self.previous {
            return Ok(());
        }
        if self.previous.is_empty() {
            self.ensure_topmost()?;
        }
        self.previous.clear();
        self.previous.extend_from_slice(boxes);
        // The layered window retains its contents. Clear only the previous rectangles
        // and labels instead of copying an entire 1440p bitmap for every frame.
        unsafe {
            let dc = GetDC(Some(self.hwnd));
            ensure!(!dc.is_invalid(), "覆盖窗口已失效");
            self.paint(dc, names);
            ReleaseDC(Some(self.hwnd), dc);
            GdiFlush().ok()?;
        }
        Ok(())
    }

    fn paint(&mut self, dc: HDC, names: &BTreeMap<usize, String>) {
        unsafe {
            let old_font = SelectObject(dc, self.font.into());
            SetBkMode(dc, TRANSPARENT);
            SetTextColor(dc, DARK);
            for rect in self.dirty.drain(..) {
                fill(dc, rect, KEY);
            }
            for b in &self.previous {
                let [x1, y1, x2, y2] = b.xyxy.map(|v| v.round() as i32);
                let mut rect = RECT {
                    left: x1 - 1,
                    top: y1 - 1,
                    right: x2 + 1,
                    bottom: y2 + 1,
                };
                self.dirty.push(rect);
                for i in 0..self.thickness + 2 {
                    if rect.left >= rect.right || rect.top >= rect.bottom {
                        break;
                    }
                    let color = if i == 0 || i == self.thickness + 1 {
                        DARK
                    } else {
                        EDGE
                    };
                    FrameRect(dc, &rect, brush(dc, color));
                    rect.left += 1;
                    rect.top += 1;
                    rect.right -= 1;
                    rect.bottom -= 1;
                }
                let name = names
                    .get(&b.class)
                    .cloned()
                    .unwrap_or_else(|| format!("#{}", b.class));
                let text: Vec<_> = format!("{name}  {:.0}%", b.score * 100.)
                    .encode_utf16()
                    .collect();
                let mut extent = SIZE::default();
                let _ = GetTextExtentPoint32W(dc, &text, &mut extent);
                let left = x1.min(self.width - extent.cx - 10).max(0);
                let top = (y1 - extent.cy - 6).max(0);
                let label = RECT {
                    left,
                    top,
                    right: left + extent.cx + 10,
                    bottom: top + extent.cy + 6,
                };
                self.dirty.push(label);
                fill(dc, label, EDGE);
                let _ = TextOutW(dc, left + 5, top + 3, &text);
            }
            SelectObject(dc, old_font);
        }
    }
}

fn brush(dc: HDC, color: COLORREF) -> HBRUSH {
    unsafe {
        SetDCBrushColor(dc, color);
        HBRUSH(GetStockObject(DC_BRUSH).0)
    }
}

fn fill(dc: HDC, rect: RECT, color: COLORREF) {
    unsafe {
        FillRect(dc, &rect, brush(dc, color));
    }
}

impl Drop for Overlay {
    fn drop(&mut self) {
        unsafe {
            let _ = UnregisterHotKey(Some(self.hwnd), 8);
            let _ = UnregisterHotKey(Some(self.hwnd), 10);
            let _ = DestroyWindow(self.hwnd);
            let _ = DeleteObject(self.font.into());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires an interactive Windows desktop"]
    fn repaint_without_a_new_detection() -> Result<()> {
        set_dpi();
        let mut overlay = Overlay::new(crate::capture::monitor(1)?)?;
        let names = BTreeMap::new();
        let sample = [Detection {
            xyxy: [100., 100., 300., 200.],
            score: 1.,
            class: 0,
        }];
        let hwnd = overlay.hwnd;
        // The overlay is excluded from capture. Inspect our own drawing surface.
        let edges = || unsafe {
            let dc = GetDC(Some(hwnd));
            let colors =
                [(100, 150), (299, 150), (200, 100), (200, 199)].map(|(x, y)| GetPixel(dc, x, y));
            ReleaseDC(Some(hwnd), dc);
            colors
        };
        assert!(overlay.pump(&names)?);
        overlay.draw(&sample, &names)?;
        assert_eq!(edges(), [EDGE; 4]);

        let damage = RECT {
            left: 98,
            top: 145,
            right: 110,
            bottom: 155,
        };
        unsafe {
            let dc = GetDC(Some(hwnd));
            fill(dc, damage, KEY);
            ReleaseDC(Some(hwnd), dc);
            InvalidateRect(Some(hwnd), Some(&damage), false).ok()?;
        }
        assert_ne!(edges()[0], EDGE);
        assert!(overlay.pump(&names)?);
        assert_eq!(edges(), [EDGE; 4]);

        // Simulate an application that becomes topmost after detection starts.
        let blocker = unsafe {
            CreateWindowExW(
                WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE,
                w!("STATIC"),
                None,
                WS_POPUP | WS_VISIBLE,
                90,
                90,
                220,
                120,
                None,
                None,
                None,
                None,
            )?
        };
        assert!(visible_windows_above(hwnd).any(|w| w == blocker));
        overlay.next_z_check = Instant::now();
        assert!(overlay.pump(&names)?);
        assert!(visible_windows_above(blocker).any(|w| w == hwnd));
        unsafe { DestroyWindow(blocker)? };

        unsafe {
            let _ = ShowWindow(hwnd, SW_HIDE);
            assert!(!IsWindowVisible(hwnd).as_bool());
        }
        overlay.next_z_check = Instant::now();
        assert!(overlay.pump(&names)?);
        assert!(unsafe { IsWindowVisible(hwnd) }.as_bool());
        assert!(overlay.pump(&names)?);
        assert_eq!(edges(), [EDGE; 4]);
        overlay.draw(&[], &names)?;
        assert!(!edges().contains(&EDGE));
        Ok(())
    }
}
