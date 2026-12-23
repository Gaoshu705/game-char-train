use anyhow::{Result, ensure};

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct Size {
    pub w: usize,
    pub h: usize,
}

impl Size {
    pub fn network(self, long_side: usize) -> Self {
        let align = |n: usize| (n * long_side).div_ceil(self.w.max(self.h) * 32) * 32;
        Self {
            w: align(self.w),
            h: align(self.h),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Detection {
    pub xyxy: [f32; 4],
    pub score: f32,
    pub class: usize,
}

impl Detection {
    fn iou(&self, other: &Self) -> f32 {
        let [x1, y1, x2, y2] = self.xyxy;
        let [a1, b1, a2, b2] = other.xyxy;
        let overlap = (x2.min(a2) - x1.max(a1)).max(0.) * (y2.min(b2) - y1.max(b1)).max(0.);
        overlap / ((x2 - x1) * (y2 - y1) + (a2 - a1) * (b2 - b1) - overlap)
    }
}

// Precompute the interpolation tables and padding once per capture resolution.
struct Sample(usize, usize, f32);

fn axis(src: usize, dst: usize) -> Vec<Sample> {
    (0..dst)
        .map(|i| {
            let x = ((i as f32 + 0.5) * src as f32 / dst as f32 - 0.5).max(0.);
            let lo = x as usize;
            Sample(lo, (lo + 1).min(src - 1), x - lo as f32)
        })
        .collect()
}

pub struct Letterbox {
    pub src: Size,
    pub net: Size,
    pub left: usize,
    pub top: usize,
    pub resized: Size,
    xs: Vec<Sample>,
    ys: Vec<Sample>,
    pub pixels: Vec<f32>,
}

impl Letterbox {
    pub fn new(src: Size, net: Size) -> Self {
        let scale = (net.w as f64 / src.w as f64).min(net.h as f64 / src.h as f64);
        let w = ((src.w as f64 * scale).round_ties_even() as usize).max(1);
        let h = ((src.h as f64 * scale).round_ties_even() as usize).max(1);
        Self {
            src,
            net,
            left: (net.w - w) / 2,
            top: (net.h - h) / 2,
            resized: Size { w, h },
            xs: axis(src.w, w),
            ys: axis(src.h, h),
            pixels: vec![114. / 255.; net.w * net.h * 3],
        }
    }

    // Interpolate directly into RGB planes. No temporary image, conversion pass or allocation.
    pub fn prepare(&mut self, bgra: &[u8], pitch: usize) {
        let area = self.net.w * self.net.h;
        let (r, gb) = self.pixels.split_at_mut(area);
        let (g, b) = gb.split_at_mut(area);
        for (y, &Sample(ya, yb, fy)) in self.ys.iter().enumerate() {
            let start = (y + self.top) * self.net.w + self.left;
            let a = &bgra[ya * pitch..][..self.src.w * 4];
            let c = &bgra[yb * pitch..][..self.src.w * 4];
            for (x, &Sample(xa, xb, fx)) in self.xs.iter().enumerate() {
                let channel = |ch: usize| {
                    let i = xa * 4 + ch;
                    let j = xb * 4 + ch;
                    let top = a[i] as f32 * (1. - fx) + a[j] as f32 * fx;
                    let bottom = c[i] as f32 * (1. - fx) + c[j] as f32 * fx;
                    (top * (1. - fy) + bottom * fy) * (1. / 255.)
                };
                r[start + x] = channel(2);
                g[start + x] = channel(1);
                b[start + x] = channel(0);
            }
        }
    }

    fn unpad(&self, [x1, y1, x2, y2]: [f32; 4]) -> Option<[f32; 4]> {
        let map = |v: f32, pad, size, resized| {
            ((v - pad as f32) * size as f32 / resized as f32).clamp(0., size as f32)
        };
        let x = |v| map(v, self.left, self.src.w, self.resized.w);
        let y = |v| map(v, self.top, self.src.h, self.resized.h);
        let xyxy = [x(x1), y(y1), x(x2), y(y2)];
        (xyxy[2] > xyxy[0] && xyxy[3] > xyxy[1]).then_some(xyxy)
    }

    pub fn decode(
        &self,
        shape: &[i64],
        data: &[f32],
        classes: usize,
        conf: f32,
        iou: f32,
    ) -> Result<Vec<Detection>> {
        ensure!(
            shape.len() == 3 && shape[0] == 1 && shape[1] >= 0 && shape[2] > 0,
            "不支持的检测输出 {shape:?}"
        );
        let (a, b) = (shape[1] as usize, shape[2] as usize);
        ensure!(a.checked_mul(b) == Some(data.len()), "输出张量尺寸不匹配");
        // Ultralytics raw [1, 4+nc, N], transposed [1, N, 4+nc], or
        // end-to-end YOLO26 / exported NMS [1, N, 6] (xyxy, score, class).
        let end_to_end = b == 6 && (classes != 2 || a <= 300);
        let channels_first = !end_to_end && if classes > 0 { a == 4 + classes } else { a < b };
        let (rows, cols) = if channels_first { (b, a) } else { (a, b) };
        ensure!(
            end_to_end || (cols >= 5 && (classes == 0 || cols == 4 + classes)),
            "检测输出 {shape:?} 不符合 YOLOv8/11/26 格式，模型有 {classes} 类"
        );
        let mut boxes = Vec::new();
        for i in 0..rows {
            let at = |j| {
                if channels_first {
                    data[j * rows + i]
                } else {
                    data[i * cols + j]
                }
            };
            let (score, class) = if end_to_end {
                let id = at(5);
                if id < 0. || id.fract() != 0. || (classes > 0 && id >= classes as f32) {
                    continue;
                }
                (at(4), id as usize)
            } else {
                let mut best = (0., 0);
                for k in 4..cols {
                    let value = at(k);
                    if value > best.0 {
                        best = (value, k - 4);
                    }
                }
                best
            };
            if !(score >= conf && score <= 1.) {
                continue;
            }
            let (x, y, w, h) = (at(0), at(1), at(2), at(3));
            let xyxy = if end_to_end {
                [x, y, w, h]
            } else {
                [x - w * 0.5, y - h * 0.5, x + w * 0.5, y + h * 0.5]
            };
            if xyxy.iter().all(|v| v.is_finite()) && xyxy[2] > xyxy[0] && xyxy[3] > xyxy[1] {
                boxes.push(Detection { xyxy, score, class });
            }
        }
        boxes.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
        let mut kept: Vec<Detection> = Vec::new();
        for item in boxes {
            if !end_to_end
                && kept
                    .iter()
                    .any(|b| b.class == item.class && b.iou(&item) > iou)
            {
                continue;
            }
            kept.push(item);
            if kept.len() == 300 {
                break;
            }
        }
        kept.retain_mut(|item| {
            if let Some(coords) = self.unpad(item.xyxy) {
                item.xyxy = coords;
                true
            } else {
                false
            }
        });
        Ok(kept)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn screen_scale_and_padding() {
        let screen = Size { w: 2560, h: 1440 };
        let net = screen.network(704);
        assert_eq!(net, Size { w: 704, h: 416 });
        let lb = Letterbox::new(screen, net);
        assert_eq!(lb.top, 10);
        assert_eq!(
            lb.unpad([0., 10., 704., 406.]),
            Some([0., 0., 2560., 1440.])
        );
        assert!(lb.unpad([1., 0., 100., 8.]).is_none());
    }

    #[test]
    fn bgra_and_strided_rows() {
        let src = Size { w: 1, h: 2 };
        let mut lb = Letterbox::new(src, src);
        lb.prepare(&[0, 0, 255, 0, 1, 2, 3, 4, 255, 0, 0, 0], 8);
        assert_eq!(lb.pixels, [1., 0., 0., 0., 0., 1.]);
    }

    #[test]
    fn raw_per_class_nms() {
        let s = Size { w: 64, h: 64 };
        let lb = Letterbox::new(s, s);
        let raw = [
            30., 30., 30., 30., 20., 20., 20., 20., 10., 10., 10., 10., 16., 16., 16., 16., 0.7,
            0.9, 0.1, 0.2, 0.1, 0.2, 0.8, 0.2,
        ];
        let boxes = lb.decode(&[1, 6, 4], &raw, 2, 0.25, 0.45).unwrap();
        assert_eq!(boxes.len(), 2);
        assert_eq!(
            boxes[0],
            Detection {
                xyxy: [25., 12., 35., 28.],
                score: 0.9,
                class: 0
            }
        );
        assert_eq!(boxes[1].class, 1);
    }

    #[test]
    fn transposed_single_class_and_portrait() {
        let screen = Size { w: 1080, h: 1920 };
        let net = screen.network(704);
        assert_eq!(net, Size { w: 416, h: 704 });
        let lb = Letterbox::new(screen, net);
        let raw = [208., 352., 396., 704., 0.9, 18., 42., 15., 28., 0.1];
        let found = lb.decode(&[1, 2, 5], &raw, 1, 0.25, 0.45).unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].xyxy, [0., 0., 1080., 1920.]);
    }

    #[test]
    fn empty_end_to_end_output() {
        let s = Size { w: 32, h: 32 };
        assert!(
            Letterbox::new(s, s)
                .decode(&[1, 0, 6], &[], 1, 0.25, 0.45)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn final_boxes_skip_padding_and_invalid_rows() {
        let s = Size { w: 100, h: 100 };
        let lb = Letterbox::new(s, s);
        let raw = [
            -5.,
            0.,
            120.,
            70.,
            0.95,
            0.,
            0.,
            0.,
            0.,
            0.,
            0.,
            0.,
            0.,
            0.,
            10.,
            10.,
            f32::NAN,
            0.,
        ];
        let boxes = lb.decode(&[1, 3, 6], &raw, 1, 0.2, 0.5).unwrap();
        assert_eq!(boxes.len(), 1);
        assert_eq!(boxes[0].xyxy, [0., 0., 100., 70.]);
        assert!(lb.decode(&[1, 2, 7], &raw, 1, 0.2, 0.5).is_err());
    }
}
