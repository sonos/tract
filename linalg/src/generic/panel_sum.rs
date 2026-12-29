fn panel_sum<T: Copy + Into<i32>>(panel: &[T], r: usize, k: usize, k4: bool, acc: &mut [i32]) {
    let acc = &mut acc[..r];
    acc.fill(0);
    if r == 0 {
        return;
    }
    if k4 {
        let panel = &panel[..r * k.div_ceil(4) * 4];
        let groups = k / 4;
        for group in panel.chunks_exact(r * 4).take(groups) {
            for (acc, quad) in acc.iter_mut().zip(group.chunks_exact(4)) {
                *acc += quad.iter().map(|&v| v.into()).sum::<i32>();
            }
        }
        if let Some(group) = panel.chunks_exact(r * 4).nth(groups) {
            for (acc, quad) in acc.iter_mut().zip(group.chunks_exact(4)) {
                *acc += quad[..k % 4].iter().map(|&v| v.into()).sum::<i32>();
            }
        }
    } else {
        for row in panel[..r * k].chunks_exact(r) {
            for (acc, &v) in acc.iter_mut().zip(row) {
                *acc += v.into();
            }
        }
    }
}

/// Column sums of a packed i8 panel, as [`crate::routines::PanelSum`] specifies.
pub fn panel_sum_i8(panel: &[i8], r: usize, k: usize, k4: bool, acc: &mut [i32]) {
    panel_sum(panel, r, k, k4, acc)
}

/// Column sums of a packed u8 panel, as [`crate::routines::PanelSum`] specifies.
pub fn panel_sum_u8(panel: &[u8], r: usize, k: usize, k4: bool, acc: &mut [i32]) {
    panel_sum(panel, r, k, k4, acc)
}

submit_routine!(I8PanelSum, PanelSum, "generic_panel_sum_i8", panel_sum_i8);
submit_routine!(U8PanelSum, PanelSum, "generic_panel_sum_u8", panel_sum_u8);

#[cfg(test)]
mod tests {
    use crate::routines::PanelSum;

    fn i8_sums() -> Vec<(&'static str, PanelSum<i8>)> {
        vec![
            ("generic", super::panel_sum_i8),
            #[cfg(target_arch = "aarch64")]
            ("arm64simd", crate::arm64::arm64simd_panel_sum_i8),
        ]
    }

    fn u8_sums() -> Vec<(&'static str, PanelSum<u8>)> {
        vec![
            ("generic", super::panel_sum_u8),
            #[cfg(target_arch = "aarch64")]
            ("arm64simd", crate::arm64::arm64simd_panel_sum_u8),
        ]
    }

    fn panel_len(r: usize, k: usize, k4: bool) -> usize {
        if k4 { r * k.div_ceil(4) * 4 } else { r * k }
    }

    fn reference<T: Copy + Into<i64>>(panel: &[T], r: usize, k: usize, k4: bool) -> Vec<i32> {
        (0..r)
            .map(|ir| {
                (0..k)
                    .map(|ik| {
                        let at = if k4 { (ik / 4) * r * 4 + ir * 4 + ik % 4 } else { ik * r + ir };
                        panel[at].into()
                    })
                    .sum::<i64>() as i32
            })
            .collect()
    }

    const RS: [usize; 9] = [1, 3, 4, 8, 12, 16, 32, 64, 68];
    const KS: [usize; 10] = [0, 1, 3, 4, 5, 7, 16, 144, 577, 4100];

    fn check<T: Copy + Into<i64> + std::fmt::Debug>(
        sums: &[(&'static str, PanelSum<T>)],
        fill: impl Fn(usize) -> T,
    ) {
        for (name, sum) in sums {
            for r in RS {
                for k in KS {
                    for k4 in [false, true] {
                        let panel: Vec<T> = (0..panel_len(r, k, k4)).map(&fill).collect();
                        let mut acc = vec![i32::MIN; r + 3];
                        sum(&panel, r, k, k4, &mut acc);
                        assert_eq!(
                            acc[..r],
                            reference(&panel, r, k, k4),
                            "{name} r={r} k={k} k4={k4}"
                        );
                        assert_eq!(acc[r..], [i32::MIN; 3], "{name} wrote past r");
                    }
                }
            }
        }
    }

    #[test]
    fn i8_sums_match_the_reference() {
        check(&i8_sums(), |i| ((i * 17 + 3) % 251) as u8 as i8);
        check(&i8_sums(), |_| i8::MIN);
        check(&i8_sums(), |_| i8::MAX);
    }

    #[test]
    fn u8_sums_match_the_reference() {
        check(&u8_sums(), |i| ((i * 13 + 9) % 251) as u8);
        check(&u8_sums(), |_| u8::MAX);
        check(&u8_sums(), |_| 0);
    }

    #[test]
    fn sums_read_unaligned_panels() {
        let (r, k) = (16, 37);
        for k4 in [false, true] {
            let len = panel_len(r, k, k4);
            let buf: Vec<i8> = (0..len + 1).map(|i| (i % 200) as u8 as i8).collect();
            let panel = &buf[1..];
            for (name, sum) in i8_sums() {
                let mut acc = vec![0; r];
                sum(panel, r, k, k4, &mut acc);
                assert_eq!(acc, reference(panel, r, k, k4), "{name} k4={k4}");
            }
        }
    }
}
