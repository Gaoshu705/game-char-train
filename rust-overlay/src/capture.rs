use std::{mem::size_of, slice, time::Instant};

use anyhow::{Context, Result, bail, ensure};
use windows::{
    Win32::{
        Foundation::{HMODULE, LPARAM, RECT},
        Graphics::{
            Direct3D::{D3D_DRIVER_TYPE_UNKNOWN, Fxc::D3DCompile},
            Direct3D11::*,
            Dxgi::{Common::*, *},
            Gdi::*,
        },
        UI::WindowsAndMessaging::MONITORINFOF_PRIMARY,
    },
    core::{BOOL, Interface, PCSTR, s},
};

use crate::vision::{Letterbox, Size};

#[derive(Clone, Copy)]
pub struct Monitor {
    handle: HMONITOR,
    pub rect: RECT,
    pub size: Size,
}

pub fn monitor(index: usize) -> Result<Monitor> {
    unsafe extern "system" fn collect(
        handle: HMONITOR,
        _: HDC,
        _: *mut RECT,
        data: LPARAM,
    ) -> BOOL {
        // EnumDisplayMonitors calls us synchronously with the list below.
        let list = unsafe { &mut *(data.0 as *mut Vec<Monitor>) };
        let mut info = MONITORINFO {
            cbSize: size_of::<MONITORINFO>() as u32,
            ..Default::default()
        };
        if unsafe { GetMonitorInfoW(handle, &mut info) }.as_bool() {
            let rect = info.rcMonitor;
            let size = Size {
                w: (rect.right - rect.left) as usize,
                h: (rect.bottom - rect.top) as usize,
            };
            let entry = Monitor { handle, rect, size };
            if info.dwFlags & MONITORINFOF_PRIMARY != 0 {
                list.insert(0, entry);
            } else {
                list.push(entry);
            }
        }
        BOOL(1)
    }
    let mut list: Vec<Monitor> = Vec::new();
    unsafe {
        EnumDisplayMonitors(
            None,
            None,
            Some(collect),
            LPARAM(&mut list as *mut _ as isize),
        )
        .ok()?;
    }
    list.get(index.wrapping_sub(1))
        .copied()
        .with_context(|| format!("显示器 {index} 不存在，共 {} 台", list.len()))
}

pub enum Capture {
    Gpu(Duplication),
    Desktop(Gdi),
}

impl Capture {
    pub fn new(monitor: Monitor, frame: &Letterbox, force_gdi: bool) -> Result<Self> {
        if !force_gdi {
            match Duplication::new(monitor, frame) {
                Ok(dx) => {
                    println!("DXGI 桌面复制 · GPU 缩放和归一化");
                    return Ok(Self::Gpu(dx));
                }
                Err(e) => eprintln!("DXGI 不可用，改用 GDI。{e:#}"),
            }
        }
        println!("GDI 桌面采集");
        Ok(Self::Desktop(Gdi::new(monitor)?))
    }

    // Pull the newest desktop surface only. No queued frames or mouse-only inference.
    pub fn next(&mut self, frame: &mut Letterbox) -> Result<Option<Instant>> {
        match self {
            Self::Gpu(dx) => dx.next(frame),
            Self::Desktop(gdi) => gdi.next(frame),
        }
    }
}

pub struct Duplication {
    output: IDXGIOutputDuplication,
    context: ID3D11DeviceContext,
    texture: ID3D11Texture2D,
    tensor: ID3D11Buffer,
    staging: ID3D11Buffer,
    len: usize,
}

fn find_output(handle: HMONITOR) -> Result<(IDXGIAdapter1, IDXGIOutput1)> {
    unsafe {
        let factory: IDXGIFactory1 = CreateDXGIFactory1()?;
        for i in 0.. {
            let Ok(adapter) = factory.EnumAdapters1(i) else {
                break;
            };
            for j in 0.. {
                let Ok(output) = adapter.EnumOutputs(j) else {
                    break;
                };
                let info = output.GetDesc()?;
                if info.Monitor == handle && info.AttachedToDesktop.as_bool() {
                    return Ok((adapter, output.cast()?));
                }
            }
        }
    }
    bail!("无法匹配 DXGI 输出")
}

impl Duplication {
    fn new(monitor: Monitor, frame: &Letterbox) -> Result<Self> {
        let (adapter, display) = find_output(monitor.handle)?;
        // All device resources and bindings live on the capture thread. The immediate
        // context holds references to the shader, views and sampler after binding.
        unsafe {
            let (mut device, mut context) = (None, None);
            D3D11CreateDevice(
                &adapter,
                D3D_DRIVER_TYPE_UNKNOWN,
                HMODULE::default(),
                D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                None,
                D3D11_SDK_VERSION,
                Some(&mut device),
                None,
                Some(&mut context),
            )?;
            let device = device.context("D3D11 device")?;
            let context = context.context("D3D11 context")?;
            let output = display.DuplicateOutput(&device)?;
            let desc = output.GetDesc();
            ensure!(
                desc.Rotation == DXGI_MODE_ROTATION_IDENTITY
                    && desc.ModeDesc.Width as usize == monitor.size.w
                    && desc.ModeDesc.Height as usize == monitor.size.h,
                "旋转屏幕或分辨率已更改"
            );
            let mut texture = None;
            device.CreateTexture2D(
                &D3D11_TEXTURE2D_DESC {
                    Width: desc.ModeDesc.Width,
                    Height: desc.ModeDesc.Height,
                    MipLevels: 1,
                    ArraySize: 1,
                    Format: DXGI_FORMAT_B8G8R8A8_UNORM,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
                    ..Default::default()
                },
                None,
                Some(&mut texture),
            )?;
            let texture = texture.context("D3D11 texture")?;
            let mut srv = None;
            device.CreateShaderResourceView(&texture, None, Some(&mut srv))?;
            context.CSSetShaderResources(0, Some(&[srv]));
            let mut sampler = None;
            device.CreateSamplerState(
                &D3D11_SAMPLER_DESC {
                    Filter: D3D11_FILTER_MIN_MAG_LINEAR_MIP_POINT,
                    AddressU: D3D11_TEXTURE_ADDRESS_CLAMP,
                    AddressV: D3D11_TEXTURE_ADDRESS_CLAMP,
                    AddressW: D3D11_TEXTURE_ADDRESS_CLAMP,
                    ComparisonFunc: D3D11_COMPARISON_NEVER,
                    MaxAnisotropy: 1,
                    ..Default::default()
                },
                Some(&mut sampler),
            )?;
            context.CSSetSamplers(0, Some(&[sampler]));
            let count = frame.pixels.len() as u32;
            let (mut tensor, mut staging) = (None, None);
            device.CreateBuffer(
                &D3D11_BUFFER_DESC {
                    ByteWidth: count * 4,
                    BindFlags: D3D11_BIND_UNORDERED_ACCESS.0 as u32,
                    ..Default::default()
                },
                None,
                Some(&mut tensor),
            )?;
            device.CreateBuffer(
                &D3D11_BUFFER_DESC {
                    ByteWidth: count * 4,
                    Usage: D3D11_USAGE_STAGING,
                    CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
                    ..Default::default()
                },
                None,
                Some(&mut staging),
            )?;
            let tensor = tensor.context("D3D11 tensor")?;
            let staging = staging.context("D3D11 staging")?;
            let mut uav = None;
            device.CreateUnorderedAccessView(
                &tensor,
                Some(&D3D11_UNORDERED_ACCESS_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_FLOAT,
                    ViewDimension: D3D11_UAV_DIMENSION_BUFFER,
                    Anonymous: D3D11_UNORDERED_ACCESS_VIEW_DESC_0 {
                        Buffer: D3D11_BUFFER_UAV {
                            FirstElement: 0,
                            NumElements: count,
                            Flags: 0,
                        },
                    },
                }),
                Some(&mut uav),
            )?;
            context.CSSetUnorderedAccessViews(0, 1, Some(&uav), None);
            let source = format!(
                "#define WIDTH {}\n#define HEIGHT {}\n#define LEFT {}\n#define TOP {}\n\
                 #define RESIZED_W {}\n#define RESIZED_H {}\n{}",
                frame.net.w,
                frame.net.h,
                frame.left,
                frame.top,
                frame.resized.w,
                frame.resized.h,
                include_str!("prepare.hlsl")
            );
            let (mut blob, mut errors) = (None, None);
            if let Err(e) = D3DCompile(
                source.as_ptr().cast(),
                source.len(),
                PCSTR::null(),
                None,
                None,
                s!("main"),
                s!("cs_5_0"),
                0,
                0,
                &mut blob,
                Some(&mut errors),
            ) {
                if let Some(msg) = errors {
                    let bytes =
                        slice::from_raw_parts(msg.GetBufferPointer().cast(), msg.GetBufferSize());
                    bail!("预处理着色器编译失败 {}", String::from_utf8_lossy(bytes));
                }
                return Err(e.into());
            }
            let blob = blob.context("D3DCompile")?;
            let bytes = slice::from_raw_parts(blob.GetBufferPointer().cast(), blob.GetBufferSize());
            let mut shader = None;
            device.CreateComputeShader(bytes, None, Some(&mut shader))?;
            context.CSSetShader(shader.as_ref(), None);
            Ok(Self {
                output,
                context,
                texture,
                tensor,
                staging,
                len: frame.pixels.len(),
            })
        }
    }

    fn next(&self, frame: &mut Letterbox) -> Result<Option<Instant>> {
        ensure!(frame.pixels.len() == self.len, "模型输入尺寸已改变");
        unsafe {
            let (mut info, mut surface) = (DXGI_OUTDUPL_FRAME_INFO::default(), None);
            match self.output.AcquireNextFrame(16, &mut info, &mut surface) {
                Err(e) if e.code() == DXGI_ERROR_WAIT_TIMEOUT => return Ok(None),
                Err(e) => return Err(e.into()),
                Ok(()) => {}
            }
            let acquired = Instant::now();
            // The acquired resource is only valid until ReleaseFrame.
            let copied = (|| -> Result<bool> {
                if info.LastPresentTime == 0 {
                    return Ok(false);
                }
                let texture: ID3D11Texture2D = surface.context("空的桌面纹理")?.cast()?;
                self.context.CopyResource(&self.texture, &texture);
                Ok(true)
            })();
            self.output.ReleaseFrame()?;
            if !copied? {
                return Ok(None);
            }
            self.context.Dispatch(
                frame.net.w.div_ceil(16) as u32,
                frame.net.h.div_ceil(16) as u32,
                1,
            );
            self.context.CopyResource(&self.staging, &self.tensor);
            let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
            self.context
                .Map(&self.staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped))?;
            // ByteWidth is exactly the persistent input buffer size, allocated above.
            let input = slice::from_raw_parts(mapped.pData.cast::<f32>(), frame.pixels.len());
            frame.pixels.copy_from_slice(input);
            self.context.Unmap(&self.staging, 0);
            Ok(Some(acquired))
        }
    }
}

pub struct Gdi {
    rect: RECT,
    screen: HDC,
    memory: HDC,
    bitmap: HBITMAP,
    previous: HGDIOBJ,
    pixels: *mut u8,
}

impl Gdi {
    fn new(monitor: Monitor) -> Result<Self> {
        unsafe {
            let screen = GetDC(None);
            ensure!(!screen.is_invalid(), "无法访问当前桌面");
            let memory = CreateCompatibleDC(Some(screen));
            let mut gdi = Self {
                rect: monitor.rect,
                screen,
                memory,
                bitmap: HBITMAP::default(),
                previous: HGDIOBJ::default(),
                pixels: std::ptr::null_mut(),
            };
            ensure!(!memory.is_invalid(), "无法创建 GDI 内存上下文");
            let info = BITMAPINFO {
                bmiHeader: BITMAPINFOHEADER {
                    biSize: size_of::<BITMAPINFOHEADER>() as u32,
                    biWidth: monitor.size.w as i32,
                    biHeight: -(monitor.size.h as i32),
                    biPlanes: 1,
                    biBitCount: 32,
                    biCompression: BI_RGB.0,
                    ..Default::default()
                },
                ..Default::default()
            };
            let mut data = std::ptr::null_mut();
            gdi.bitmap = CreateDIBSection(Some(screen), &info, DIB_RGB_COLORS, &mut data, None, 0)?;
            gdi.previous = SelectObject(memory, gdi.bitmap.into());
            ensure!(
                !gdi.previous.is_invalid() && !data.is_null(),
                "无法绑定桌面位图"
            );
            gdi.pixels = data.cast();
            Ok(gdi)
        }
    }

    fn next(&self, frame: &mut Letterbox) -> Result<Option<Instant>> {
        let Size { w, h } = frame.src;
        ensure!(
            w == (self.rect.right - self.rect.left) as usize
                && h == (self.rect.bottom - self.rect.top) as usize,
            "屏幕尺寸已改变"
        );
        let acquired = Instant::now();
        unsafe {
            BitBlt(
                self.memory,
                0,
                0,
                w as i32,
                h as i32,
                Some(self.screen),
                self.rect.left,
                self.rect.top,
                SRCCOPY,
            )?;
            GdiFlush().ok()?;
            frame.prepare(slice::from_raw_parts(self.pixels, w * h * 4), w * 4);
        }
        Ok(Some(acquired))
    }
}

impl Drop for Gdi {
    fn drop(&mut self) {
        unsafe {
            if !self.previous.is_invalid() {
                SelectObject(self.memory, self.previous);
            }
            if !self.bitmap.is_invalid() {
                let _ = DeleteObject(self.bitmap.into());
            }
            if !self.memory.is_invalid() {
                let _ = DeleteDC(self.memory);
            }
            ReleaseDC(None, self.screen);
        }
    }
}
