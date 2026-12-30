use tract_core::internal::*;
use tract_gpu::tensor::DeviceTensor;
use tract_transformers::ops::sdpa::Sdpa;

use crate::kernels::shaders::{EntryPoint, LayoutKind, ShaderDtype, pack_u32s, preamble};
use crate::utils::{element_offset, get_wgpu_buffer};
use crate::{register_wgpu_op, with_wgpu_queue};

/// How the flash kernel applies an optional score mask.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum FlashMaskKind {
    None,
    Additive,
    Bool,
}

impl FlashMaskKind {
    fn from_mask(mask: Option<&DeviceTensor>) -> Self {
        match mask.map(|m| m.datum_type()) {
            None => Self::None,
            Some(dt) if dt == bool::datum_type() => Self::Bool,
            Some(_) => Self::Additive,
        }
    }

    fn stem(self) -> &'static str {
        match self {
            Self::None => "flash_sdpa",
            Self::Additive => "flash_sdpa_mask",
            Self::Bool => "flash_sdpa_bool_mask",
        }
    }

    fn binding_count(self) -> u8 {
        if self == Self::None { 4 } else { 5 }
    }
}

/// Whether an additive or bool mask broadcasts onto the score matrix
/// `[batch, head, sq, sk]`.
fn mask_flash_ok(q: &TypedFact, k: &TypedFact, mask: &TypedFact) -> bool {
    let rank = q.rank();
    let dtype_ok = mask.datum_type == q.datum_type || mask.datum_type == bool::datum_type();
    if mask.rank() != rank || !dtype_ok {
        return false;
    }
    let (Ok(sq), Ok(sk)) = (q.shape[rank - 2].to_usize(), k.shape[rank - 2].to_usize()) else {
        return false;
    };
    if mask.shape[rank - 2].to_usize().ok() != Some(sq)
        || mask.shape[rank - 1].to_usize().ok() != Some(sk)
    {
        return false;
    }
    (0..rank - 2).all(|axis| match (mask.shape[axis].to_usize(), q.shape[axis].to_usize()) {
        (Ok(1), Ok(_)) => true,
        (Ok(m), Ok(q)) => m == q,
        _ => false,
    })
}

/// Whether the flash kernel takes this `Sdpa`: f16 or f32 throughout, rank 3
/// or 4 Q, K and V, and concrete head dims within [`FLASH_SDPA_MAX_HEAD_DIM`]
/// for f32 or [`FLASH_SDPA_MAX_HEAD_DIM_F16`] for f16. Rank 3 is one head.
/// Rank 4 is grouped-query attention when the query-head count is a positive
/// multiple of the key/value head count, including multi-head attention where
/// those counts match. The batch axes match, and K and V share every axis but
/// the value channel. Either causal, dropping a score when `key > query + (sk - sq)`, or with
/// an optional additive or bool mask that broadcasts onto the scores; not both.
pub fn flash_sdpa_supported(facts: &[&TypedFact], op: &Sdpa) -> bool {
    if crate::kernels::TRACT_DISABLE_WGPU_FLASH.get() {
        return false;
    }
    match facts.len() {
        3 => {}
        4 if !op.is_causal && mask_flash_ok(facts[0], facts[1], facts[3]) => {}
        _ => return false,
    }
    let [qf, kf, vf] = [facts[0], facts[1], facts[2]];
    let rank = qf.rank();
    if !matches!(rank, 3 | 4)
        || kf.rank() != rank
        || vf.rank() != rank
        || !matches!(qf.datum_type, DatumType::F16 | DatumType::F32)
        || kf.datum_type != qf.datum_type
        || vf.datum_type != qf.datum_type
        || !flash_sdpa_heads_match(qf, kf)
        || kf.shape[..rank - 1] != vf.shape[..rank - 1]
    {
        return false;
    }
    let dim = |f: &TypedFact| f.shape[rank - 1].to_usize().ok();
    match (dim(qf), dim(kf), dim(vf)) {
        (Some(d), Some(dk), Some(dv)) => {
            let max = if qf.datum_type == DatumType::F16 {
                FLASH_SDPA_MAX_HEAD_DIM_F16
            } else {
                FLASH_SDPA_MAX_HEAD_DIM
            };
            d == dk && d <= max && dv <= max
        }
        _ => false,
    }
}

/// Rank 3 shares the batch. Rank 4 shares the batch, and query heads are a
/// positive multiple of the key/value heads (`groups = q_heads / kv_heads`).
fn flash_sdpa_heads_match(q: &TypedFact, k: &TypedFact) -> bool {
    let rank = q.rank();
    if q.shape[..rank - 2] == k.shape[..rank - 2] {
        return true;
    }
    if rank != 4 || q.shape[0] != k.shape[0] {
        return false;
    }
    match (q.shape[1].to_usize().ok(), k.shape[1].to_usize().ok()) {
        (Some(qh), Some(kh)) => kh > 0 && qh >= kh && qh % kh == 0,
        _ => false,
    }
}

/// (batch, head, position, channel) strides of a rank 3 or 4 attention operand.
fn bhsd_strides(t: &DeviceTensor) -> [u32; 4] {
    let s = t.strides();
    if s.len() == 3 {
        [s[0] as u32, 0, s[1] as u32, s[2] as u32]
    } else {
        [s[0] as u32, s[1] as u32, s[2] as u32, s[3] as u32]
    }
}

/// Score strides `[batch, head, query, key]`. A mask dimension of 1 broadcasts.
fn mask_score_strides(mask: &DeviceTensor, q: &DeviceTensor) -> [u32; 4] {
    let ms = mask.strides();
    let msh = mask.shape();
    let stride = |axis: usize| if msh[axis] == 1 { 0 } else { ms[axis] as u32 };
    if q.rank() == 4 {
        [stride(0), stride(1), stride(2), stride(3)]
    } else {
        [stride(0), 0, stride(1), stride(2)]
    }
}

pub fn wgpu_flash_sdpa_dispatch(
    scale: f32,
    causal: bool,
    q: &DeviceTensor,
    k: &DeviceTensor,
    v: &DeviceTensor,
    mask: Option<&DeviceTensor>,
    output: &DeviceTensor,
) -> TractResult<()> {
    with_wgpu_queue(|queue| {
        for t in [q, k, v, output] {
            queue.retain_tensor(t);
        }
        if let Some(mask) = mask {
            queue.retain_tensor(mask);
        }
        let dt = ShaderDtype::from_datum(q.datum_type())?;
        let rank = q.rank();
        let (sq, d) = (q.shape()[rank - 2], q.shape()[rank - 1]);
        let (sk, dv) = (k.shape()[rank - 2], v.shape()[rank - 1]);
        let (batch, heads, groups) = if rank == 4 {
            let (qh, kh) = (q.shape()[1], k.shape()[1]);
            ensure!(kh > 0 && qh % kh == 0);
            (q.shape()[0], qh, qh / kh)
        } else {
            (q.shape()[0], 1, 1)
        };
        let kind = FlashMaskKind::from_mask(mask);
        let layout = LayoutKind::Chain(kind.binding_count());
        let stem = kind.stem();
        let pipeline = queue.context().chain_pipeline(
            (stem, dt, d, dv),
            layout,
            EntryPoint::typed(stem, dt),
            || flash_sdpa_module(dt, d, dv, kind),
        )?;
        let mut buffers = vec![get_wgpu_buffer(q), get_wgpu_buffer(k), get_wgpu_buffer(v)];
        if let Some(mask) = mask {
            buffers.push(get_wgpu_buffer(mask));
        }
        buffers.push(get_wgpu_buffer(output));
        let bg = queue.context().bind_group(layout, &buffers, queue.uniform())?;
        let mut vals = vec![
            element_offset(q, 0) as u32,
            element_offset(k, 0) as u32,
            element_offset(v, 0) as u32,
            element_offset(output, 0) as u32,
            sq as u32,
            sk as u32,
            scale.to_bits(),
            u32::from(causal),
        ];
        for t in [q, k, v, output] {
            vals.extend_from_slice(&bhsd_strides(t));
        }
        vals.extend_from_slice(&[groups as u32, 0, 0, 0]);
        if let Some(mask) = mask {
            vals.extend_from_slice(&[element_offset(mask, 0) as u32, 0, 0, 0]);
            vals.extend_from_slice(&mask_score_strides(mask, q));
        }
        let dyn_off = queue.alloc_uniform(&pack_u32s(&vals))?;
        let grid = [sq.div_ceil(FLASH_SDPA_ROWS) as u32, heads as u32, batch as u32];
        queue.dispatch_grid("flash_sdpa", &pipeline, &bg, dyn_off, grid)
    })
}

register_wgpu_op!(Sdpa, |source, node, op| {
    rule_if!(flash_sdpa_supported(&source.node_input_facts(node.id)?, op));
    let d = source.node_input_facts(node.id)?[0].shape.last().unwrap().to_usize()?;
    let scale = match &op.scale {
        Some(s) => s.cast_to_scalar::<f32>()?,
        None => 1.0 / (d as f32).sqrt(),
    };
    Ok(Some(Box::new(crate::ops::sdpa::WgpuFlashSdpa { scale, causal: op.is_causal })))
});

/// Query rows of a flash-attention workgroup.
pub const FLASH_SDPA_ROWS: usize = 32;
/// Keys a flash-attention workgroup stages per step.
pub const FLASH_SDPA_KEYS: usize = 64;
/// Largest f32 head dim, for queries, keys and values alike, the flash-attention
/// kernel takes. An f32 head of 64 does not fit the default 16 KiB workgroup
/// storage with these tiles.
pub const FLASH_SDPA_MAX_HEAD_DIM: usize = 48;
/// Largest f16 head dim the flash kernel takes. An f16 head wider than
/// [`FLASH_SDPA_MAX_HEAD_DIM`] stages [`FLASH_SDPA_KEYS_F16_WIDE`] keys. An f16
/// head wider than [`FLASH_SDPA_TX_CHANNELS`] stages [`FLASH_SDPA_KEYS_F16_D128`]
/// keys and keeps a second f32 accumulator for the value channels past what
/// `tx` covers. f32 stays at [`FLASH_SDPA_MAX_HEAD_DIM`].
pub const FLASH_SDPA_MAX_HEAD_DIM_F16: usize = 128;
/// Value channels one flash thread owns: `tx` in `0..16`, four lanes each.
const FLASH_SDPA_TX_CHANNELS: usize = 64;
/// Keys staged per step for an f16 head wider than [`FLASH_SDPA_MAX_HEAD_DIM`]
/// and no wider than [`FLASH_SDPA_TX_CHANNELS`].
const FLASH_SDPA_KEYS_F16_WIDE: usize = 32;
/// Keys staged per step for an f16 head wider than [`FLASH_SDPA_TX_CHANNELS`].
/// Sixteen keys, with the query tile, the key or value tile, the probabilities
/// and the reduction, stay inside 16 KiB at head dim 128.
const FLASH_SDPA_KEYS_F16_D128: usize = 16;

/// Key tile of one flash workgroup. f16 heads wider than
/// [`FLASH_SDPA_TX_CHANNELS`] use [`FLASH_SDPA_KEYS_F16_D128`]; f16 heads wider
/// than [`FLASH_SDPA_MAX_HEAD_DIM`] use [`FLASH_SDPA_KEYS_F16_WIDE`]; every
/// other accepted shape uses [`FLASH_SDPA_KEYS`].
fn flash_sdpa_keys(dt: ShaderDtype, d: usize, dv: usize) -> usize {
    if dt != ShaderDtype::F16 {
        FLASH_SDPA_KEYS
    } else if d > FLASH_SDPA_TX_CHANNELS || dv > FLASH_SDPA_TX_CHANNELS {
        FLASH_SDPA_KEYS_F16_D128
    } else if d > FLASH_SDPA_MAX_HEAD_DIM || dv > FLASH_SDPA_MAX_HEAD_DIM {
        FLASH_SDPA_KEYS_F16_WIDE
    } else {
        FLASH_SDPA_KEYS
    }
}

/// Reads four consecutive channels of one position of `src` from `base`, zero
/// past `len`, with every lane named rather than indexed.
fn flash_sdpa_loader(t: &str, src: &str, len: usize) -> String {
    let lanes: Vec<String> = (0..4)
        .map(|j| format!("select({t}(0.0), {src}[base + min(c4 * 4u + {j}u, {last}u) * stride], c4 * 4u + {j}u < {len}u)", last = len - 1))
        .collect();
    format!(
        "fn quad_{src}(base: u32, c4: u32, stride: u32) -> vec4<{t}> {{\n    return vec4<{t}>({});\n}}\n",
        lanes.join(", ")
    )
}

/// Unmasked attention, softmax(scale Q Kᵀ) V, without the score matrix: one
/// workgroup per [`FLASH_SDPA_ROWS`] queries of one (batch, query head) walks the
/// keys [`flash_sdpa_keys`] at a time, keeping a running maximum and sum per
/// query and rescaling its output accumulators as the maximum grows. Each of the
/// 128 threads holds a four-by-four block of the scores and four rows by four
/// value columns of the output, all in f32. A value head wider than
/// [`FLASH_SDPA_TX_CHANNELS`] keeps a second f32 accumulator for columns
/// `tx + 16`. The query tile, the key or value block and the probabilities are
/// staged in workgroup memory in the tensor type. `d` and `dv` are the
/// query/key and value head dims, at most [`FLASH_SDPA_MAX_HEAD_DIM`] for f32
/// and [`FLASH_SDPA_MAX_HEAD_DIM_F16`] for f16. Q, K, V and the output are read
/// through
/// (batch, head, position, channel) strides. Workgroup `x` tiles the queries,
/// `y` is the query head and `z` the batch. Key and value head `y / groups` is
/// shared by `groups` query heads, where `groups = q_heads / kv_heads`.
/// `params.causal != 0` drops a score when
/// `key > query + (sk - sq)`, the CPU causal predicate; otherwise every key
/// before `sk` is kept. A mask input is read through broadcasting
/// `[batch, head, query, key]` strides: an additive mask is added to each
/// scaled score; a bool mask (bytes packed four to a word) drops a score where
/// it is false.
fn flash_sdpa_module(dt: ShaderDtype, d: usize, dv: usize, kind: FlashMaskKind) -> String {
    let masked = kind != FlashMaskKind::None;
    let t = dt.wgsl();
    let mask_ty = if kind == FlashMaskKind::Bool { "u32" } else { t };
    let suf = dt.suffix();
    let rows = FLASH_SDPA_ROWS;
    let keys = flash_sdpa_keys(dt, d, dv);
    let kgroups = keys / 4;
    let wide_v = dv > FLASH_SDPA_TX_CHANNELS;
    let o_hi = if wide_v {
        "    var o_hi = array<vec4<f32>, 4>(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));\n"
    } else {
        ""
    };
    let d4 = d.div_ceil(4);
    let dv4 = dv.div_ceil(4);
    let kv_len = keys * d4.max(dv4);
    let mut s = preamble(dt);
    s.push_str(&format!(
        r#"
struct Params {{
    off_q: u32,
    off_k: u32,
    off_v: u32,
    off_o: u32,
    sq: u32,
    sk: u32,
    scale: f32,
    causal: u32,
    q_s: vec4<u32>,
    k_s: vec4<u32>,
    v_s: vec4<u32>,
    o_s: vec4<u32>,
    groups: u32,
    _g0: u32,
    _g1: u32,
    _g2: u32,
    {mask_fields}
}}

@group(0) @binding(0) var<storage, read> q: array<{t}>;
@group(0) @binding(1) var<storage, read> k: array<{t}>;
@group(0) @binding(2) var<storage, read> v: array<{t}>;
{bindings}

var<workgroup> q_tile: array<vec4<{t}>, {q_len}>;
var<workgroup> kv_tile: array<vec4<{t}>, {kv_len}>;
var<workgroup> p_tile: array<vec4<{t}>, {p_len}>;
var<workgroup> red: array<f32, {red_len}>;

{loaders}

@compute @workgroup_size(128)
fn {entry}_{suf}(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {{
    let row0 = wid.x * {rows}u;
    let h = wid.y;
    let b = wid.z;
    let tx = lid % 16u;
    let ty = lid / 16u;
    let q_base = params.off_q + b * params.q_s.x + h * params.q_s.y;
    let kvh = h / params.groups;
    let k_base = params.off_k + b * params.k_s.x + kvh * params.k_s.y;
    let v_base = params.off_v + b * params.v_s.x + kvh * params.v_s.y;
    let o_base = params.off_o + b * params.o_s.x + h * params.o_s.y;

    for (var i = lid; i < {q_len}u; i += 128u) {{
        let r = i / {d4}u;
        var val = vec4<{t}>(0.0);
        if (row0 + r < params.sq) {{
            val = quad_q(q_base + (row0 + r) * params.q_s.z, i % {d4}u, params.q_s.w);
        }}
        q_tile[i] = val;
    }}

    var m = array<f32, 4>(-3.0e38, -3.0e38, -3.0e38, -3.0e38);
    var l = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
    var o = array<vec4<f32>, 4>(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
{o_hi}
    for (var kb = 0u; kb < params.sk; kb += {keys}u) {{
        for (var i = lid; i < {kd_len}u; i += 128u) {{
            let c = i / {d4}u;
            var val = vec4<{t}>(0.0);
            if (kb + c < params.sk) {{
                val = quad_k(k_base + (kb + c) * params.k_s.z, i % {d4}u, params.k_s.w);
            }}
            kv_tile[i] = val;
        }}
        workgroupBarrier();
"#,
        q_len = rows * d4,
        entry = kind.stem(),
        mask_fields = if masked {
            "off_m: u32,\n    _m0: u32,\n    _m1: u32,\n    _m2: u32,\n    m_s: vec4<u32>,"
        } else {
            ""
        },
        bindings = if masked {
            format!(
                "@group(0) @binding(3) var<storage, read> mask: array<{mask_ty}>;\n@group(0) @binding(4) var<storage, read_write> outp: array<{t}>;\n@group(0) @binding(5) var<uniform> params: Params;"
            )
        } else {
            format!(
                "@group(0) @binding(3) var<storage, read_write> outp: array<{t}>;\n@group(0) @binding(4) var<uniform> params: Params;"
            )
        },
        p_len = rows * keys / 4,
        loaders = [("q", d), ("k", d), ("v", dv)]
            .iter()
            .map(|(src, len)| flash_sdpa_loader(t, src, *len))
            .collect::<String>(),
        red_len = rows * 16,
        kd_len = keys * d4,
        o_hi = o_hi,
    ));
    for r in 0..4 {
        for c in 0..4 {
            s += &format!("        var s{r}_{c} = 0.0;\n");
        }
    }
    if kgroups < 16 {
        s += &format!("        if (tx < {kgroups}u) {{\n");
    }
    s += &format!("        for (var e = 0u; e < {d4}u; e++) {{\n");
    for r in 0..4 {
        s += &format!("            let a{r} = vec4<f32>(q_tile[(ty * 4u + {r}u) * {d4}u + e]);\n");
    }
    for c in 0..4 {
        s += &format!("            let b{c} = vec4<f32>(kv_tile[(tx * 4u + {c}u) * {d4}u + e]);\n");
    }
    for r in 0..4 {
        for c in 0..4 {
            s += &format!("            s{r}_{c} += dot(a{r}, b{c});\n");
        }
    }
    s += "        }\n";
    if kgroups < 16 {
        s += "        }\n";
    }
    s += "        let kidx = vec4<u32>(kb + tx * 4u) + vec4<u32>(0u, 1u, 2u, 3u);\n";
    s += "        let in_sk = kidx < vec4<u32>(params.sk);\n";
    s += "        let causal_on = params.causal != 0u;\n";
    s += "        let causal_enabled = vec4<bool>(causal_on, causal_on, causal_on, causal_on);\n";
    for r in 0..4 {
        s += &format!(
            "        let lim{r} = i32(row0 + ty * 4u + {r}u) + i32(params.sk) - i32(params.sq);\n        let causal_ok{r} = vec4<i32>(kidx) <= vec4<i32>(lim{r});\n        let keep{r} = in_sk & (!causal_enabled | causal_ok{r});\n"
        );
        let score = if masked {
            s += &format!(
                r#"        let qrow{r} = row0 + ty * 4u + {r}u;
        let k0{r} = kb + tx * 4u;
        let qsafe{r} = min(qrow{r}, params.sq - 1u);
        let mb{r} = params.off_m + b * params.m_s.x + h * params.m_s.y + qsafe{r} * params.m_s.z;
"#
            );
            if kind == FlashMaskKind::Bool {
                s += &format!(
                    r#"        let mi0{r} = mb{r} + min(k0{r}, params.sk - 1u) * params.m_s.w;
        let mi1{r} = mb{r} + min(k0{r} + 1u, params.sk - 1u) * params.m_s.w;
        let mi2{r} = mb{r} + min(k0{r} + 2u, params.sk - 1u) * params.m_s.w;
        let mi3{r} = mb{r} + min(k0{r} + 3u, params.sk - 1u) * params.m_s.w;
        let mkeep{r} = vec4<bool>(
            ((mask[mi0{r} / 4u] >> ((mi0{r} % 4u) * 8u)) & 0xffu) != 0u,
            ((mask[mi1{r} / 4u] >> ((mi1{r} % 4u) * 8u)) & 0xffu) != 0u,
            ((mask[mi2{r} / 4u] >> ((mi2{r} % 4u) * 8u)) & 0xffu) != 0u,
            ((mask[mi3{r} / 4u] >> ((mi3{r} % 4u) * 8u)) & 0xffu) != 0u);
"#
                );
                format!(
                    "select(vec4<f32>(-3.0e38), vec4<f32>(s{r}_0, s{r}_1, s{r}_2, s{r}_3) * params.scale, keep{r} & vec4<bool>(qrow{r} < params.sq) & mkeep{r})"
                )
            } else {
                s += &format!(
                    r#"        let mk{r} = vec4<f32>(
            f32(mask[mb{r} + min(k0{r}, params.sk - 1u) * params.m_s.w]),
            f32(mask[mb{r} + min(k0{r} + 1u, params.sk - 1u) * params.m_s.w]),
            f32(mask[mb{r} + min(k0{r} + 2u, params.sk - 1u) * params.m_s.w]),
            f32(mask[mb{r} + min(k0{r} + 3u, params.sk - 1u) * params.m_s.w]));
"#
                );
                format!(
                    "select(vec4<f32>(-3.0e38), vec4<f32>(s{r}_0, s{r}_1, s{r}_2, s{r}_3) * params.scale + mk{r}, keep{r} & vec4<bool>(qrow{r} < params.sq))"
                )
            }
        } else {
            format!(
                "select(vec4<f32>(-3.0e38), vec4<f32>(s{r}_0, s{r}_1, s{r}_2, s{r}_3) * params.scale, keep{r})"
            )
        };
        if kgroups < 16 {
            s += &format!(
                "        let raw{r} = {score};\n        let sr{r} = select(vec4<f32>(-3.0e38), raw{r}, vec4<bool>(tx < {kgroups}u));\n"
            );
        } else {
            s += &format!("        let sr{r} = {score};\n");
        }
        s += &format!(
            "        red[(ty * 4u + {r}u) * 16u + tx] = max(max(sr{r}.x, sr{r}.y), max(sr{r}.z, sr{r}.w));\n"
        );
    }
    s += &format!(
        r#"        workgroupBarrier();
        for (var i = lid; i < {vd_len}u; i += 128u) {{
            let j = i / {dv4}u;
            var val = vec4<{t}>(0.0);
            if (kb + j < params.sk) {{
                val = quad_v(v_base + (kb + j) * params.v_s.z, i % {dv4}u, params.v_s.w);
            }}
            kv_tile[i] = val;
        }}
"#,
        vd_len = keys * dv4,
    );
    for r in 0..4 {
        s += &format!(
            r#"        {{
            var mx = m[{r}];
            for (var j = 0u; j < {kgroups}u; j++) {{ mx = max(mx, red[(ty * 4u + {r}u) * 16u + j]); }}
            let alpha = exp(m[{r}] - mx);
            m[{r}] = mx;
            let p = exp(sr{r} - vec4<f32>(mx));
            l[{r}] = l[{r}] * alpha + p.x + p.y + p.z + p.w;
            o[{r}] *= alpha;
            {o_hi_scale}if (tx < {kgroups}u) {{ p_tile[(ty * 4u + {r}u) * {kgroups}u + tx] = vec4<{t}>(p); }}
        }}
"#,
            o_hi_scale =
                if wide_v { format!("o_hi[{r}] *= alpha;\n            ") } else { String::new() },
        );
    }
    let pv: String = ["x", "y", "z", "w"]
        .iter()
        .enumerate()
        .map(|(jj, c)| {
            format!(
                "                let v{jj} = vec4<f32>(kv_tile[(j4 * 4u + {jj}u) * {dv4}u + tx]);
                o[0] += p0.{c} * v{jj};
                o[1] += p1.{c} * v{jj};
                o[2] += p2.{c} * v{jj};
                o[3] += p3.{c} * v{jj};
"
            )
        })
        .collect();
    let pv_hi: String = ["x", "y", "z", "w"]
        .iter()
        .enumerate()
        .map(|(jj, c)| {
            format!(
                "                let vh{jj} = vec4<f32>(kv_tile[(j4 * 4u + {jj}u) * {dv4}u + tx + 16u]);
                o_hi[0] += p0.{c} * vh{jj};
                o_hi[1] += p1.{c} * vh{jj};
                o_hi[2] += p2.{c} * vh{jj};
                o_hi[3] += p3.{c} * vh{jj};
"
            )
        })
        .collect();
    let hi_pv = if wide_v {
        format!(
            r#"        if (tx + 16u < {dv4}u) {{
            for (var j4 = 0u; j4 < {kgroups}u; j4++) {{
                let p0 = vec4<f32>(p_tile[(ty * 4u) * {kgroups}u + j4]);
                let p1 = vec4<f32>(p_tile[(ty * 4u + 1u) * {kgroups}u + j4]);
                let p2 = vec4<f32>(p_tile[(ty * 4u + 2u) * {kgroups}u + j4]);
                let p3 = vec4<f32>(p_tile[(ty * 4u + 3u) * {kgroups}u + j4]);
{pv_hi}            }}
        }}
"#
        )
    } else {
        String::new()
    };
    let hi_store = if wide_v {
        format!(
            r#"    if (tx + 16u < {dv4}u) {{
        for (var r = 0u; r < 4u; r++) {{
            let row = row0 + ty * 4u + r;
            if (row >= params.sq) {{ continue; }}
            var sum = 0.0;
            for (var j = 0u; j < {kgroups}u; j++) {{ sum += red[(ty * 4u + r) * 16u + j]; }}
            let val = o_hi[r] / sum;
            for (var j = 0u; j < 4u; j++) {{
                let c = (tx + 16u) * 4u + j;
                if (c < {dv}u) {{
                    outp[o_base + row * params.o_s.z + c * params.o_s.w] = {t}(val[j]);
                }}
            }}
        }}
    }}
"#
        )
    } else {
        String::new()
    };
    s += &format!(
        r#"        workgroupBarrier();
        if (tx < {dv4}u) {{
            for (var j4 = 0u; j4 < {kgroups}u; j4++) {{
                let p0 = vec4<f32>(p_tile[(ty * 4u) * {kgroups}u + j4]);
                let p1 = vec4<f32>(p_tile[(ty * 4u + 1u) * {kgroups}u + j4]);
                let p2 = vec4<f32>(p_tile[(ty * 4u + 2u) * {kgroups}u + j4]);
                let p3 = vec4<f32>(p_tile[(ty * 4u + 3u) * {kgroups}u + j4]);
{pv}
            }}
        }}
{hi_pv}        workgroupBarrier();
    }}

    for (var r = 0u; r < 4u; r++) {{
        red[(ty * 4u + r) * 16u + tx] = l[r];
    }}
    workgroupBarrier();
    if (tx < {dv4}u) {{
        for (var r = 0u; r < 4u; r++) {{
            let row = row0 + ty * 4u + r;
            if (row >= params.sq) {{ continue; }}
            var sum = 0.0;
            for (var j = 0u; j < {kgroups}u; j++) {{ sum += red[(ty * 4u + r) * 16u + j]; }}
            let val = o[r] / sum;
            for (var j = 0u; j < 4u; j++) {{
                let c = tx * 4u + j;
                if (c < {dv}u) {{
                    outp[o_base + row * params.o_s.z + c * params.o_s.w] = {t}(val[j]);
                }}
            }}
        }}
    }}
{hi_store}}}
"#
    );
    s
}

#[cfg(test)]
mod tests {
    use tract_core::internal::*;

    use crate::test_utils::{fill, transformed};

    /// Attention shapes: queries and keys off the tile sizes, rank 3 and 4, a value
    /// head dim unlike the query's, the largest f32 head dim the flash kernel takes,
    /// f16 including head dims of 64 and 128, and an explicit scale; causal
    /// attention with `sk > sq`, for f32 and for f16 head dims of 64 and 128; f32
    /// head dims of 64 and 128 fall back to primitives, still all on the device.
    #[test]
    fn flash_sdpa_matches_cpu() -> TractResult<()> {
        use tract_transformers::ops::sdpa::Sdpa;
        #[rustfmt::skip]
        #[allow(clippy::type_complexity)]
        let cases: [(&[usize], usize, usize, usize, usize, bool, Option<f32>, bool, bool, Option<usize>); 16] = [
            // prefix, sq, sk, d, dv, f16, scale, causal, flash, kv_heads
            (&[2, 3], 70, 77, 40, 40, false, None, false, true, None),
            (&[2], 33, 128, 16, 24, false, Some(0.3), false, true, None),
            (&[1, 2], 64, 64, 48, 48, false, None, false, true, None),
            (&[2, 3], 70, 77, 40, 40, true, None, false, true, None),
            (&[1, 2], 40, 200, 8, 8, true, None, false, true, None),
            (&[1, 2], 40, 50, 64, 64, true, None, false, true, None),
            (&[1, 2], 40, 50, 128, 128, true, None, false, true, None),
            (&[1, 2], 40, 50, 64, 64, false, None, false, false, None),
            (&[1, 2], 40, 50, 128, 128, false, None, false, false, None),
            (&[1, 4], 48, 80, 32, 32, false, None, true, true, None),
            (&[1, 4], 48, 80, 64, 64, true, None, true, true, None),
            (&[1, 4], 48, 80, 128, 128, true, None, true, true, None),

            (&[1, 8], 48, 80, 32, 32, false, None, false, true, Some(2)),
            (&[1, 8], 48, 80, 32, 32, false, None, true, true, Some(2)),
            (&[1, 8], 48, 80, 64, 64, true, None, true, true, Some(2)),
            (&[1, 4], 48, 80, 128, 128, true, None, false, true, Some(1)),
        ];
        for (i, (prefix, sq, sk, d, dv, f16_, scale, causal, flash, kv_heads)) in
            cases.into_iter().enumerate()
        {
            let dt = if f16_ { f16::datum_type() } else { f32::datum_type() };
            let mut kv_prefix = prefix.to_vec();
            if let Some(kh) = kv_heads {
                *kv_prefix.last_mut().unwrap() = kh;
            }
            let shape = |prefix: &[usize], s: usize, c: usize| {
                prefix.iter().copied().chain([s, c]).collect::<Vec<_>>()
            };
            let values = |seed, shape: &[usize]| -> TractResult<Tensor> {
                let centred: Vec<f32> =
                    fill(seed, shape.iter().product()).iter().map(|x| x + 1.5).collect();
                Ok(Tensor::from_shape(shape, &centred)?.cast_to_dt(dt)?.into_owned())
            };
            let inputs = [
                values(1, &shape(prefix, sq, d))?,
                values(2, &shape(&kv_prefix, sk, d))?,
                values(3, &shape(&kv_prefix, sk, dv))?,
            ];
            let mut model = TypedModel::default();
            let wires = ["q", "k", "v"]
                .iter()
                .zip(&inputs)
                .map(|(name, t)| model.add_source(*name, dt.fact(t.shape())))
                .collect::<TractResult<Vec<_>>>()?;
            let op = Sdpa {
                scale: scale.map(tensor0),
                out_dt: dt,
                compute_dt: Some(f32::datum_type()),
                is_causal: causal,
            };
            let y = model.wire_node("sdpa", op, &wires)?[0];
            model.select_output_outlets(&[y])?;
            let translated = transformed(model.clone())?;
            crate::ensure_wgpu_coverage(&translated).with_context(|| format!("case {i}"))?;
            let flashed =
                translated.nodes().iter().any(|n| n.op_is::<crate::ops::sdpa::WgpuFlashSdpa>());
            ensure!(flashed == flash, "case {i}: flash kernel used: {flashed}");
            let rt = tract_core::runtime::runtime_for_name("wgpu")?.context("no wgpu runtime")?;
            let tv = || inputs.iter().map(|t| t.clone().into_tvalue()).collect::<TVec<_>>();
            let g = rt.prepare(model.clone())?.run(tv())?.remove(0).into_tensor();
            let c = Arc::new(SimplePlan::new(model)?).run(tv())?.remove(0).into_tensor();
            g.close_enough(&c, Approximation::Approximate).with_context(|| format!("case {i}"))?;
        }
        Ok(())
    }
    /// Additive mask, broadcast over heads, for f32 and for f16 head dims of 64
    /// and 128. Same graph with and without flash.
    #[test]
    fn flash_sdpa_mask_matches_cpu() -> TractResult<()> {
        use tract_transformers::ops::sdpa::Sdpa;
        for (dt, d) in [(f32::datum_type(), 16), (f16::datum_type(), 64), (f16::datum_type(), 128)]
        {
            let (b, h, sq, sk) = (1usize, 2, 40, 50);
            let tensor = |seed, shape: &[usize]| -> TractResult<Tensor> {
                let n = shape.iter().product();
                Ok(Tensor::from_shape(shape, &fill(seed, n))?.cast_to_dt(dt)?.into_owned())
            };
            let q = tensor(1, &[b, h, sq, d])?;
            let k = tensor(2, &[b, h, sk, d])?;
            let v = tensor(3, &[b, h, sk, d])?;
            let mask = tensor(4, &[1, 1, sq, sk])?;
            let mut model = TypedModel::default();
            let wires = ["q", "k", "v", "mask"]
                .iter()
                .zip([&q, &k, &v, &mask])
                .map(|(name, t)| model.add_source(*name, dt.fact(t.shape())))
                .collect::<TractResult<Vec<_>>>()?;
            let y = model.wire_node(
                "sdpa",
                Sdpa {
                    scale: None,
                    out_dt: dt,
                    compute_dt: Some(f32::datum_type()),
                    is_causal: false,
                },
                &wires,
            )?[0];
            model.select_output_outlets(&[y])?;
            let translated = transformed(model.clone())?;
            ensure!(
                translated.nodes().iter().any(|n| n.op_is::<crate::ops::sdpa::WgpuFlashSdpa>()),
                "{dt:?} d={d}: flash not taken"
            );
            let rt = tract_core::runtime::runtime_for_name("wgpu")?.context("no wgpu runtime")?;
            let inputs = tvec![q.into(), k.into(), v.into(), mask.into()];
            let g = rt.prepare(model.clone())?.run(inputs.clone())?.remove(0).into_tensor();
            let c = Arc::new(SimplePlan::new(model)?).run(inputs)?.remove(0).into_tensor();
            g.close_enough(&c, Approximation::Approximate)
                .with_context(|| format!("{dt:?} d={d}"))?;
        }
        Ok(())
    }

    /// Bool mask, broadcast over heads: keep where true, drop where false. For
    /// f32 and for f16 head dims of 64 and 128.
    #[test]
    fn flash_sdpa_bool_mask_matches_cpu() -> TractResult<()> {
        use tract_transformers::ops::sdpa::Sdpa;
        for (dt, d) in [(f32::datum_type(), 16), (f16::datum_type(), 64), (f16::datum_type(), 128)]
        {
            let (b, h, sq, sk) = (1usize, 2, 40, 50);
            let tensor = |seed, shape: &[usize]| -> TractResult<Tensor> {
                let n = shape.iter().product();
                Ok(Tensor::from_shape(shape, &fill(seed, n))?.cast_to_dt(dt)?.into_owned())
            };
            let q = tensor(1, &[b, h, sq, d])?;
            let k = tensor(2, &[b, h, sk, d])?;
            let v = tensor(3, &[b, h, sk, d])?;
            let mask_vals: Vec<bool> = (0..sq * sk).map(|i| (i % 3) != 0).collect();
            let mask = Tensor::from_shape(&[1, 1, sq, sk], &mask_vals)?;
            let mut model = TypedModel::default();
            let wires = [
                model.add_source("q", dt.fact(q.shape()))?,
                model.add_source("k", dt.fact(k.shape()))?,
                model.add_source("v", dt.fact(v.shape()))?,
                model.add_source("mask", bool::fact(mask.shape()))?,
            ];
            let y = model.wire_node(
                "sdpa",
                Sdpa {
                    scale: None,
                    out_dt: dt,
                    compute_dt: Some(f32::datum_type()),
                    is_causal: false,
                },
                &wires,
            )?[0];
            model.select_output_outlets(&[y])?;
            let translated = transformed(model.clone())?;
            ensure!(
                translated.nodes().iter().any(|n| n.op_is::<crate::ops::sdpa::WgpuFlashSdpa>()),
                "{dt:?} d={d}: flash not taken"
            );
            let rt = tract_core::runtime::runtime_for_name("wgpu")?.context("no wgpu runtime")?;
            let inputs = tvec![q.into(), k.into(), v.into(), mask.into()];
            let g = rt.prepare(model.clone())?.run(inputs.clone())?.remove(0).into_tensor();
            let c = Arc::new(SimplePlan::new(model)?).run(inputs)?.remove(0).into_tensor();
            g.close_enough(&c, Approximation::Approximate)
                .with_context(|| format!("{dt:?} d={d}"))?;
        }
        Ok(())
    }

    /// Causal flash against the exploded causal graph on one shape: f16, rank 4,
    /// batch 1, 8 heads, 512 queries, 512 keys, head dim 48.
    #[test]
    #[ignore]
    fn bench_causal_flash_sdpa_vs_unfused() -> TractResult<()> {
        use tract_transformers::ops::sdpa::Sdpa;
        let dt = f16::datum_type();
        let (b, h, s, d) = (1usize, 8, 512, 48);
        let shape = [b, h, s, d];
        let values = |seed| -> TractResult<Tensor> {
            let centred: Vec<f32> =
                fill(seed, shape.iter().product()).iter().map(|x| x + 1.5).collect();
            Ok(Tensor::from_shape(&shape, &centred)?.cast_to_dt(dt)?.into_owned())
        };
        let inputs = [values(1)?, values(2)?, values(3)?];
        let build = |explode: bool| -> TractResult<TypedModel> {
            let mut model = TypedModel::default();
            let wires = ["q", "k", "v"]
                .iter()
                .map(|name| model.add_source(*name, dt.fact(shape)))
                .collect::<TractResult<Vec<_>>>()?;
            let op = Sdpa {
                scale: None,
                out_dt: dt,
                compute_dt: Some(f32::datum_type()),
                is_causal: true,
            };
            let y = model.wire_node("sdpa", op.clone(), &wires)?[0];
            model.select_output_outlets(&[y])?;
            if explode {
                let patch = {
                    let node = model.node_by_name("sdpa")?;
                    op.patch_sdpa(&model, node)?.context("causal sdpa did not explode")?
                };
                patch.apply(&mut model)?;
            }
            let translated = transformed(model.clone())?;
            let flashed =
                translated.nodes().iter().any(|n| n.op_is::<crate::ops::sdpa::WgpuFlashSdpa>());
            ensure!(flashed != explode, "explode={explode} flash={flashed}");
            Ok(model)
        };
        let rt = tract_core::runtime::runtime_for_name("wgpu")?.context("no wgpu runtime")?;
        let flash = rt.prepare(build(false)?)?;
        let unfused = rt.prepare(build(true)?)?;
        let tv = || inputs.iter().map(|t| t.clone().into_tvalue()).collect::<TVec<_>>();
        let time = |plan: &dyn Runnable| -> TractResult<f64> {
            for _ in 0..2 {
                plan.run(tv())?;
            }
            let start = std::time::Instant::now();
            let n = 5u32;
            for _ in 0..n {
                plan.run(tv())?;
            }
            Ok(start.elapsed().as_secs_f64() / f64::from(n))
        };
        let flash_s = time(flash.as_ref())?;
        let unfused_s = time(unfused.as_ref())?;
        println!(
            "causal flash vs unfused, f16, B={b} H={h} Sq={s} Sk={s} D={d}: flash {flash_ms:.3} ms, unfused {unfused_ms:.3} ms",
            flash_ms = flash_s * 1e3,
            unfused_ms = unfused_s * 1e3,
        );
        Ok(())
    }

    /// Grouped-query flash against the exploded graph on one shape: f16, rank 4,
    /// batch 1, 8 query heads, 2 key/value heads, 512 queries, 512 keys, head dim 48.
    #[test]
    #[ignore]
    fn bench_gqa_flash_sdpa_vs_unfused() -> TractResult<()> {
        use tract_transformers::ops::sdpa::Sdpa;
        let dt = f16::datum_type();
        let (b, hq, hkv, s, d) = (1usize, 8, 2, 512, 48);
        let q_shape = [b, hq, s, d];
        let kv_shape = [b, hkv, s, d];
        let values = |seed, shape: &[usize]| -> TractResult<Tensor> {
            let centred: Vec<f32> =
                fill(seed, shape.iter().product()).iter().map(|x| x + 1.5).collect();
            Ok(Tensor::from_shape(shape, &centred)?.cast_to_dt(dt)?.into_owned())
        };
        let inputs = [values(1, &q_shape)?, values(2, &kv_shape)?, values(3, &kv_shape)?];
        let build = |explode: bool| -> TractResult<TypedModel> {
            let mut model = TypedModel::default();
            let wires = ["q", "k", "v"]
                .iter()
                .zip([&q_shape, &kv_shape, &kv_shape])
                .map(|(name, shape)| model.add_source(*name, dt.fact(*shape)))
                .collect::<TractResult<Vec<_>>>()?;
            let op = Sdpa {
                scale: None,
                out_dt: dt,
                compute_dt: Some(f32::datum_type()),
                is_causal: false,
            };
            let y = model.wire_node("sdpa", op.clone(), &wires)?[0];
            model.select_output_outlets(&[y])?;
            if explode {
                let patch = {
                    let node = model.node_by_name("sdpa")?;
                    op.patch_sdpa(&model, node)?.context("gqa sdpa did not explode")?
                };
                patch.apply(&mut model)?;
            }
            let translated = transformed(model.clone())?;
            let flashed =
                translated.nodes().iter().any(|n| n.op_is::<crate::ops::sdpa::WgpuFlashSdpa>());
            ensure!(flashed != explode, "explode={explode} flash={flashed}");
            Ok(model)
        };
        let rt = tract_core::runtime::runtime_for_name("wgpu")?.context("no wgpu runtime")?;
        let flash = rt.prepare(build(false)?)?;
        let unfused = rt.prepare(build(true)?)?;
        let tv = || inputs.iter().map(|t| t.clone().into_tvalue()).collect::<TVec<_>>();
        let time = |plan: &dyn Runnable| -> TractResult<f64> {
            for _ in 0..2 {
                plan.run(tv())?;
            }
            let start = std::time::Instant::now();
            let n = 5u32;
            for _ in 0..n {
                plan.run(tv())?;
            }
            Ok(start.elapsed().as_secs_f64() / f64::from(n))
        };
        let flash_s = time(flash.as_ref())?;
        let unfused_s = time(unfused.as_ref())?;
        println!(
            "gqa flash vs unfused, f16, B={b} Hq={hq} Hkv={hkv} Sq={s} Sk={s} D={d}: flash {flash_ms:.3} ms, unfused {unfused_ms:.3} ms",
            flash_ms = flash_s * 1e3,
            unfused_ms = unfused_s * 1e3,
        );
        Ok(())
    }
}
