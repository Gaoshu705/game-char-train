use std::{
    collections::BTreeMap,
    env,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::Instant,
};

use anyhow::{Context, Result, bail, ensure};
use clap::ValueEnum;
use half::{f16, slice::HalfFloatSliceExt};
use ort::{
    environment::Environment,
    ep,
    session::Session,
    value::{TensorElementType, TensorRef},
};

use crate::vision::{Detection, Letterbox, Size};

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Device {
    Auto,
    Rtx,
    Dml,
    Cpu,
}

fn python() -> PathBuf {
    if let Some(path) = env::var_os("YOLO_PYTHON") {
        return path.into();
    }
    // Double-clicking the executable from Explorer does not activate Conda.
    if let Ok(exe) = env::current_exe()
        && let Ok(path) = std::fs::read_to_string(exe.with_file_name("python-path.txt"))
        && Path::new(path.trim()).is_file()
    {
        return path.trim().into();
    }
    "python".into()
}

pub fn import(path: &Path, size: Size, fp16: bool) -> Result<PathBuf> {
    ensure!(path.is_file(), "找不到模型文件 {}", path.display());
    match path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase()
        .as_str()
    {
        "onnx" => Ok(path.to_owned()),
        "pt" => {
            println!("导入 {}，首次转换可能需要数秒…", path.display());
            let output = Command::new(python())
                .args(["-X", "utf8", "-c", include_str!("../export_model.py")])
                .arg(path)
                .arg(size.h.to_string())
                .arg(size.w.to_string())
                .arg(if fp16 { "fp16" } else { "fp32" })
                .stdin(Stdio::null())
                .stderr(Stdio::inherit())
                .output()
                .context("无法启动 Python，请激活 yolo-game 或设置 YOLO_PYTHON")?;
            let stdout = String::from_utf8_lossy(&output.stdout);
            ensure!(output.status.success(), "导出 ONNX 失败\n{stdout}");
            let onnx = PathBuf::from(stdout.lines().last().context("导出结果为空")?);
            ensure!(onnx.is_file(), "找不到转换后的模型 {}", onnx.display());
            Ok(onnx)
        }
        _ => bail!("请选择 Ultralytics 检测模型 .pt 或 .onnx"),
    }
}

fn session(env: &Environment, path: &Path, device: Device) -> ort::Result<Session> {
    let builder = Session::builder(env)?
        .with_parallel_execution(false)?
        .with_intra_threads(if device == Device::Cpu { 4 } else { 1 })?;
    let mut builder = match device {
        Device::Dml => {
            let dml = ep::DirectML::default()
                .with_performance_preference(ep::directml::PerformancePreference::HighPerformance);
            builder
                .with_memory_pattern(false)?
                .with_execution_providers([dml.build().error_on_failure()])?
        }
        Device::Rtx => {
            let rtx = ep::NVRTX::default().with_max_workspace(512 * 1024 * 1024);
            builder.with_execution_providers([rtx.build().error_on_failure()])?
        }
        Device::Cpu => builder,
        Device::Auto => unreachable!(),
    };
    builder.commit_from_file(path)
}

pub struct Detector {
    session: Session,
    pub names: BTreeMap<usize, String>,
    pub frame: Letterbox,
    half_input: Option<Vec<f16>>,
    float_output: Vec<f32>,
    conf: f32,
    iou: f32,
}

impl Detector {
    pub fn open(
        path: &Path,
        src: Size,
        fallback: Size,
        device: Device,
        conf: f32,
        iou: f32,
    ) -> Result<Self> {
        let env = ort::init().build()?;
        let mut fastest = None;
        let mut best = f64::INFINITY;
        let mut chosen = device;
        let devices = if device == Device::Auto {
            &[Device::Dml, Device::Rtx, Device::Cpu][..]
        } else {
            std::slice::from_ref(&device)
        };
        for &candidate in devices {
            if candidate == Device::Rtx
                && device == Device::Auto
                && !env::current_exe()?
                    .with_file_name("tensorrt_rtx_1_4.dll")
                    .is_file()
            {
                continue;
            }
            let trial = || -> Result<_> {
                let session = session(&env, path, candidate)?;
                ensure!(
                    session.inputs().len() == 1 && session.outputs().len() == 1,
                    "仅支持单输入、单输出的 YOLO 检测模型"
                );
                let input = session.inputs()[0].dtype();
                let shape = input.tensor_shape().context("输入不是张量")?;
                ensure!(
                    matches!(
                        input.tensor_type(),
                        Some(TensorElementType::Float32 | TensorElementType::Float16)
                    ) && shape.len() == 4
                        && matches!(shape[0], 1 | -1)
                        && shape[1] == 3,
                    "需要 FP16 或 FP32 NCHW 输入 [1,3,H,W]，实际为 {input:?}"
                );
                let dim = |n, default| if n == -1 { default } else { n as usize };
                let net = Size {
                    w: dim(shape[3], fallback.w),
                    h: dim(shape[2], fallback.h),
                };
                ensure!(
                    (1..=4096).contains(&net.w) && (1..=4096).contains(&net.h),
                    "无效模型尺寸 {net:?}"
                );
                let metadata = session.metadata()?;
                if let Some(task) = metadata.custom("task") {
                    ensure!(task == "detect", "模型任务为 {task}，需要 detect");
                }
                let names = metadata
                    .custom("names")
                    .and_then(|text| serde_yaml_ng::from_str(&text).ok())
                    .unwrap_or_default();
                drop(metadata);
                let half_input = (input.tensor_type() == Some(TensorElementType::Float16))
                    .then(|| vec![f16::ZERO; net.w * net.h * 3]);
                let mut detector = Self {
                    session,
                    names,
                    frame: Letterbox::new(src, net),
                    half_input,
                    float_output: Vec::new(),
                    conf,
                    iou,
                };
                // Include transfers and postprocessing. Discard initialization and shader JIT.
                for _ in 0..3 {
                    detector.detect()?;
                }
                let mut samples = [0.; 11];
                for cost in &mut samples {
                    let start = Instant::now();
                    detector.detect()?;
                    *cost = start.elapsed().as_secs_f64() * 1e3;
                }
                samples.sort_unstable_by(f64::total_cmp);
                Ok((detector, samples[samples.len() / 2]))
            };
            match trial() {
                Ok((detector, ms)) => {
                    println!("{candidate:?} 预热后推理中位数 {ms:.2} ms");
                    if ms < best {
                        best = ms;
                        chosen = candidate;
                        fastest = Some(detector);
                    }
                }
                Err(e) if device == Device::Auto => eprintln!("{candidate:?} 不可用，{e:#}"),
                Err(e) => return Err(e).context(format!("{candidate:?} 初始化失败")),
            }
        }
        let detector = fastest.context("没有可用的推理后端，请检查模型和运行库")?;
        let net = detector.frame.net;
        println!(
            "使用 {chosen:?}，模型输入 {}×{}，{}",
            net.w,
            net.h,
            path.display()
        );
        Ok(detector)
    }

    pub fn detect(&mut self) -> Result<Vec<Detection>> {
        let Size { w, h } = self.frame.net;
        let dims = [1, 3, h, w];
        let outputs = if let Some(half) = &mut self.half_input {
            half.convert_from_f32_slice(&self.frame.pixels);
            let input = TensorRef::from_array_view((dims, half.as_slice()))?;
            self.session.run(ort::inputs![input])?
        } else {
            let input = TensorRef::from_array_view((dims, self.frame.pixels.as_slice()))?;
            self.session.run(ort::inputs![input])?
        };
        let (shape, data) = if outputs[0].dtype().tensor_type() == Some(TensorElementType::Float16)
        {
            let (shape, values) = outputs[0].try_extract_tensor::<f16>()?;
            self.float_output.resize(values.len(), 0.);
            values.convert_to_f32_slice(&mut self.float_output);
            (shape, self.float_output.as_slice())
        } else {
            outputs[0].try_extract_tensor::<f32>()?
        };
        self.frame
            .decode(shape, data, self.names.len(), self.conf, self.iou)
    }
}
