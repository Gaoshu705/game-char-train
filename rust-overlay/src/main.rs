mod capture;
mod model;
mod overlay;
mod vision;

use std::{
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, ensure};
use clap::Parser;
use model::{Detector, Device};
use vision::{Detection, Size};

#[derive(Parser)]
#[command(version, about = "实时 YOLO 检测框 · F8 暂停/继续，F10 退出")]
struct Args {
    /// Ultralytics 检测模型 .onnx 或可信的 .pt 文件
    #[arg(long)]
    model: Option<PathBuf>,
    /// 后端，auto 预热并比较可用设备的实际耗时
    #[arg(long, value_enum, default_value = "auto")]
    device: Device,
    /// .pt 导出与动态 ONNX 的输入长边，须为 32 的倍数
    #[arg(long, default_value_t = 704)]
    imgsz: usize,
    /// 导入 .pt 时保留 FP32，默认优先 FP16
    #[arg(long)]
    fp32: bool,
    /// 强制使用 GDI 截屏，便于兼容性排查
    #[arg(long)]
    gdi: bool,
    #[arg(long, default_value_t = 0.25)]
    conf: f32,
    #[arg(long, default_value_t = 0.45)]
    iou: f32,
    /// 显示器编号，1 为主显示器
    #[arg(long, default_value_t = 1)]
    monitor: usize,
    /// 不加载模型或采集画面，在选定显示器中央显示 5 秒测试框
    #[arg(long, conflicts_with_all = ["model", "image", "frames"])]
    test_overlay: bool,
    /// 帧率上限，0 表示不主动限速
    #[arg(long, default_value_t = 0)]
    fps: u32,
    /// 运行指定帧数后退出
    #[arg(long)]
    frames: Option<u32>,
    /// 单张图片或图片目录离线测试，不截屏
    #[arg(long)]
    image: Option<PathBuf>,
    /// 由父进程通过关闭标准输入停止检测
    #[arg(long, hide = true)]
    stop_on_eof: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        (0.0..=1.0).contains(&args.conf) && args.conf > 0.0,
        "conf 需在 (0,1] 范围内"
    );
    ensure!((0.0..=1.0).contains(&args.iou), "iou 需在 [0,1] 范围内");
    ensure!(
        args.monitor > 0 && args.frames != Some(0),
        "显示器编号和运行帧数必须大于 0"
    );
    ensure!(
        (32..=4096).contains(&args.imgsz) && args.imgsz.is_multiple_of(32),
        "imgsz 必须为 32 到 4096 之间的 32 的倍数"
    );
    overlay::set_dpi();
    if args.test_overlay {
        return test_overlay(&args);
    }
    let model = match &args.model {
        Some(path) => path.clone(),
        None => match overlay::select_model()? {
            Some(path) => path,
            None => return Ok(()),
        },
    };
    if let Some(source) = &args.image {
        return test_images(&args, &model, source);
    }
    run_screen(&args, &model)
}

fn stop_signal(on_eof: bool) -> Arc<AtomicBool> {
    let stop = Arc::new(AtomicBool::new(false));
    if on_eof {
        let stop = stop.clone();
        thread::spawn(move || {
            let _ = std::io::stdin().read_line(&mut String::new());
            stop.store(true, Ordering::Relaxed);
        });
    }
    stop
}

fn test_overlay(args: &Args) -> Result<()> {
    let stop = stop_signal(args.stop_on_eof);
    let monitor = capture::monitor(args.monitor)?;
    let mut overlay = overlay::Overlay::new(monitor)?;
    let names = std::collections::BTreeMap::from([(0, "绘框自检".to_owned())]);
    let (w, h) = (monitor.size.w as f32, monitor.size.h as f32);
    let sample = [Detection {
        xyxy: [w * 0.4, h * 0.4, w * 0.6, h * 0.6],
        score: 1.,
        class: 0,
    }];
    println!("屏幕中央应显示绿色测试框，5 秒后自动关闭。F8 暂停或继续，F10 退出。");
    let end = Instant::now() + Duration::from_secs(5);
    while Instant::now() < end && !stop.load(Ordering::Relaxed) && overlay.pump(&names)? {
        overlay.draw(if overlay.paused { &[] } else { &sample }, &names)?;
        thread::sleep(Duration::from_millis(16));
    }
    Ok(())
}

fn test_images(args: &Args, model: &Path, source: &Path) -> Result<()> {
    let mut files = if source.is_dir() {
        let mut files = Vec::new();
        for entry in source.read_dir()? {
            let path = entry?.path();
            if let Some(ext) = path.extension().and_then(|s| s.to_str())
                && ["png", "jpg", "jpeg", "bmp"].contains(&ext.to_ascii_lowercase().as_str())
            {
                files.push(path);
            }
        }
        files
    } else {
        vec![source.to_owned()]
    };
    files.sort();
    let (w, h) = image::image_dimensions(files.first().context("没有可测试的图片")?)?;
    let src = Size {
        w: w as usize,
        h: h as usize,
    };
    let mut detector = args.detector(model, src)?;
    let mut elapsed = Vec::new();
    let mut infer = Vec::new();
    for path in files {
        let mut image = image::open(&path)?.into_rgba8();
        let size = Size {
            w: image.width() as usize,
            h: image.height() as usize,
        };
        if detector.frame.src != size {
            detector.frame = vision::Letterbox::new(size, detector.frame.net);
        }
        for pixel in image.chunks_exact_mut(4) {
            pixel.swap(0, 2);
        }
        for iteration in 0..args.frames.unwrap_or(1) {
            let start = Instant::now();
            detector.frame.prepare(&image, 4 * size.w);
            let before = Instant::now();
            let boxes = detector.detect()?;
            infer.push(before.elapsed().as_secs_f64() * 1e3);
            elapsed.push(start.elapsed().as_secs_f64() * 1e3);
            if iteration == 0 {
                println!("{} | {} 个目标", path.display(), boxes.len());
                for b in boxes {
                    let name = detector
                        .names
                        .get(&b.class)
                        .cloned()
                        .unwrap_or_else(|| b.class.to_string());
                    println!("  {name} {:.4} {:.1?}", b.score, b.xyxy);
                }
            }
        }
    }
    infer.sort_unstable_by(f64::total_cmp);
    elapsed.sort_unstable_by(f64::total_cmp);
    let n = elapsed.len();
    println!(
        "{n} 帧 | 推理含后处理 P50 {:.2} ms | 含预处理 P50 {:.2} ms / P95 {:.2} ms",
        infer[n / 2],
        elapsed[n / 2],
        elapsed[(n * 95).div_ceil(100) - 1]
    );
    Ok(())
}

fn run_screen(args: &Args, model: &Path) -> Result<()> {
    let stop = stop_signal(args.stop_on_eof);
    let monitor = capture::monitor(args.monitor)?;
    println!(
        "显示器 {} · {}×{}",
        args.monitor, monitor.size.w, monitor.size.h
    );
    let mut detector = args.detector(model, monitor.size)?;
    if stop.load(Ordering::Relaxed) {
        return Ok(());
    }
    let mut capture = capture::Capture::new(monitor, &detector.frame, args.gdi)?;
    let mut overlay = overlay::Overlay::new(monitor)?;
    println!("检测已启动 · F8 暂停/继续 · F10 退出");
    let interval = if args.fps == 0 {
        Duration::ZERO
    } else {
        Duration::from_secs_f64(1. / args.fps as f64)
    };
    let mut next = Instant::now();
    let mut last_log = next;
    let mut last_frame = next;
    let mut total = 0u64;
    let mut count = 0u32;
    let mut timing = [0.; 3];
    while overlay.pump(&detector.names)? && !stop.load(Ordering::Relaxed) {
        if overlay.paused {
            overlay.draw(&[], &detector.names)?;
            thread::sleep(Duration::from_millis(30));
            last_frame = Instant::now();
            last_log = last_frame;
            count = 0;
            timing = [0.; 3];
            continue;
        }
        if let Some(delay) = next.checked_duration_since(Instant::now()) {
            thread::sleep(delay.min(Duration::from_millis(16)));
            continue;
        }
        let acquired = match capture.next(&mut detector.frame) {
            Ok(Some(acquired)) => acquired,
            Ok(None) => {
                if args.frames.is_some() && last_frame.elapsed() > Duration::from_secs(5) {
                    println!("桌面没有新帧，结束限帧测试");
                    break;
                }
                continue;
            }
            Err(e) if matches!(capture, capture::Capture::Gpu(_)) => {
                eprintln!("桌面复制中断，切换到 GDI。{e:#}");
                capture = capture::Capture::new(monitor, &detector.frame, true)?;
                continue;
            }
            Err(e) => return Err(e),
        };
        last_frame = Instant::now();
        next = acquired + interval;
        let boxes = detector.detect()?;
        let after_infer = Instant::now();
        overlay.draw(&boxes, &detector.names)?;
        let end = Instant::now();
        timing[0] += (last_frame - acquired).as_secs_f64() * 1e3;
        timing[1] += (after_infer - last_frame).as_secs_f64() * 1e3;
        timing[2] += (end - after_infer).as_secs_f64() * 1e3;
        total += 1;
        count += 1;
        let done = args.frames.is_some_and(|n| total >= u64::from(n));
        if done || last_log.elapsed() >= Duration::from_secs(3) {
            let fps = count as f64 / last_log.elapsed().as_secs_f64();
            let [grab, infer, draw] = timing.map(|d| d / count as f64);
            println!(
                "{total} 帧 | {fps:.1} FPS | 处理 {:.2} ms（采集预处理 {grab:.2} / 推理 {infer:.2} / 绘框 {draw:.2}）| {} 个目标",
                grab + infer + draw,
                boxes.len()
            );
            last_log = end;
            count = 0;
            timing = [0.; 3];
        }
        if done {
            break;
        }
    }
    println!("屏幕检测已停止");
    Ok(())
}

impl Args {
    fn detector(&self, model: &Path, src: Size) -> Result<Detector> {
        let fallback = src.network(self.imgsz);
        let half = !self.fp32
            && self.device != Device::Cpu
            && model
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("pt"));
        let load = |fp16| {
            let path = model::import(model, fallback, fp16)?;
            Detector::open(&path, src, fallback, self.device, self.conf, self.iou)
        };
        match load(half) {
            Err(e) if half => {
                eprintln!("FP16 不可用，重试 FP32。{e:#}");
                load(false)
            }
            result => result,
        }
    }
}
