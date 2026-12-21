# Writes the tiny decoder fixtures into tests/fixtures/ AND computes the expected
# outputs with an independent scalar reference (this script, .NET double math:
# [Math]::Sqrt/Exp/Sin/Cos). No tigr_transformer, tigr_tensor, tigr_compute or
# tigr_modelio code is involved, so the comparison in tests/test_transformer.tg
# is between two independent implementations.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File tests\make_fixtures.ps1
#
# Model (decoder-only causal, Llama/HF layout and tensor names):
#   n_layers=2 d_model=8 n_heads=2 n_kv_heads=1 head_dim=4 ffn_dim=12 vocab=16
#   rope_theta=10000 norm_eps=1e-5, RoPE "rotate_half" pairing (i, i+head_dim/2),
#   gated MLP down(silu(gate x) * up x), untied lm_head, f32 weights.
# Input tokens: 3 0 7 3 (positions 0..3).
$ErrorActionPreference = 'Stop'
$dir = Join-Path $PSScriptRoot 'fixtures'
New-Item -ItemType Directory -Force $dir | Out-Null

$C_L = 2; $C_D = 8; $C_H = 2; $C_KV = 1; $C_HD = 4; $C_F = 12; $C_V = 16
$C_THETA = 10000.0; $C_EPS = 1e-5
$C_TOKENS = @(3, 0, 7, 3)
$C_T = $C_TOKENS.Count

# ---- deterministic weights (LCG), rounded to binary32 ----
$script:state = [long]20261221
function Next-Rand([double]$scale) {
    $script:state = ($script:state * 1103515245 + 12345) % 2147483648
    return ([double]$script:state / 2147483648.0 - 0.5) * $scale
}
function New-Weights([int]$n, [double]$scale, [double]$offset) {
    $o = New-Object double[] $n
    for ($i = 0; $i -lt $n; $i++) { $o[$i] = [double][single]($offset + (Next-Rand $scale)) }
    return ,$o
}

$names = New-Object System.Collections.Generic.List[string]
$shapes = New-Object System.Collections.Generic.List[object]
$data = @{}
function Add-W([string]$name, [int[]]$shape, [double]$scale, [double]$offset) {
    $n = 1; foreach ($d in $shape) { $n *= $d }
    $names.Add($name); $shapes.Add($shape)
    $data[$name] = New-Weights $n $scale $offset
}
Add-W 'model.embed_tokens.weight' @($C_V, $C_D) 2.0 0.0
for ($l = 0; $l -lt $C_L; $l++) {
    $p = "model.layers.$l."
    Add-W ($p + 'input_layernorm.weight') @($C_D) 0.4 1.0
    Add-W ($p + 'self_attn.q_proj.weight') @(($C_H * $C_HD), $C_D) 1.0 0.0
    Add-W ($p + 'self_attn.k_proj.weight') @(($C_KV * $C_HD), $C_D) 1.0 0.0
    Add-W ($p + 'self_attn.v_proj.weight') @(($C_KV * $C_HD), $C_D) 1.0 0.0
    Add-W ($p + 'self_attn.o_proj.weight') @($C_D, ($C_H * $C_HD)) 1.0 0.0
    Add-W ($p + 'post_attention_layernorm.weight') @($C_D) 0.4 1.0
    Add-W ($p + 'mlp.gate_proj.weight') @($C_F, $C_D) 1.0 0.0
    Add-W ($p + 'mlp.up_proj.weight') @($C_F, $C_D) 1.0 0.0
    Add-W ($p + 'mlp.down_proj.weight') @($C_D, $C_F) 1.0 0.0
}
Add-W 'model.norm.weight' @($C_D) 0.4 1.0
Add-W 'lm_head.weight' @($C_V, $C_D) 1.0 0.0

# ---- independent scalar reference (double) ----
function RmsNorm([double[]]$x, [double[]]$w) {   # x: [T*D] row-major
    $o = New-Object double[] ($C_T * $C_D)
    for ($t = 0; $t -lt $C_T; $t++) {
        $ss = 0.0
        for ($i = 0; $i -lt $C_D; $i++) { $ss += $x[$t * $C_D + $i] * $x[$t * $C_D + $i] }
        $r = 1.0 / [Math]::Sqrt($ss / $C_D + $C_EPS)
        for ($i = 0; $i -lt $C_D; $i++) { $o[$t * $C_D + $i] = $x[$t * $C_D + $i] * $r * $w[$i] }
    }
    return ,$o
}
function Linear([double[]]$x, [int]$nin, [double[]]$w, [int]$nout) {  # y[t,o] = sum_i w[o,i] x[t,i]
    $o = New-Object double[] ($C_T * $nout)
    for ($t = 0; $t -lt $C_T; $t++) {
        for ($j = 0; $j -lt $nout; $j++) {
            $s = 0.0
            for ($i = 0; $i -lt $nin; $i++) { $s += $w[$j * $nin + $i] * $x[$t * $nin + $i] }
            $o[$t * $nout + $j] = $s
        }
    }
    return ,$o
}
function Rope([double[]]$x, [int]$nh) {           # x: [T, nh*HD], rotate_half pairing
    $w = $nh * $C_HD; $half = $C_HD / 2
    $o = New-Object double[] ($C_T * $w)
    for ($t = 0; $t -lt $C_T; $t++) {
        for ($h = 0; $h -lt $nh; $h++) {
            $b = $t * $w + $h * $C_HD
            for ($i = 0; $i -lt $half; $i++) {
                $ang = $t * [Math]::Pow($C_THETA, -2.0 * $i / $C_HD)
                $c = [Math]::Cos($ang); $s = [Math]::Sin($ang)
                $x1 = $x[$b + $i]; $x2 = $x[$b + $i + $half]
                $o[$b + $i] = $x1 * $c - $x2 * $s
                $o[$b + $i + $half] = $x2 * $c + $x1 * $s
            }
        }
    }
    return ,$o
}
function Attention([double[]]$q, [double[]]$k, [double[]]$v) {
    $qw = $C_H * $C_HD; $kw = $C_KV * $C_HD; $grp = $C_H / $C_KV
    $o = New-Object double[] ($C_T * $qw)
    $scale = 1.0 / [Math]::Sqrt($C_HD)
    for ($t = 0; $t -lt $C_T; $t++) {
        for ($h = 0; $h -lt $C_H; $h++) {
            $kh = [Math]::Floor($h / $grp)
            $sc = New-Object double[] ($t + 1)
            $mx = [double]::NegativeInfinity
            for ($j = 0; $j -le $t; $j++) {
                $s = 0.0
                for ($i = 0; $i -lt $C_HD; $i++) { $s += $q[$t * $qw + $h * $C_HD + $i] * $k[$j * $kw + $kh * $C_HD + $i] }
                $sc[$j] = $s * $scale
                if ($sc[$j] -gt $mx) { $mx = $sc[$j] }
            }
            $z = 0.0
            for ($j = 0; $j -le $t; $j++) { $sc[$j] = [Math]::Exp($sc[$j] - $mx); $z += $sc[$j] }
            for ($i = 0; $i -lt $C_HD; $i++) {
                $acc = 0.0
                for ($j = 0; $j -le $t; $j++) { $acc += ($sc[$j] / $z) * $v[$j * $kw + $kh * $C_HD + $i] }
                $o[$t * $qw + $h * $C_HD + $i] = $acc
            }
        }
    }
    return ,$o
}
function AddVec([double[]]$a, [double[]]$b) {
    $o = New-Object double[] $a.Length
    for ($i = 0; $i -lt $a.Length; $i++) { $o[$i] = $a[$i] + $b[$i] }
    return ,$o
}

$x = New-Object double[] ($C_T * $C_D)
for ($t = 0; $t -lt $C_T; $t++) { for ($i = 0; $i -lt $C_D; $i++) { $x[$t * $C_D + $i] = $data['model.embed_tokens.weight'][$C_TOKENS[$t] * $C_D + $i] } }
$taps = @{}
for ($l = 0; $l -lt $C_L; $l++) {
    $p = "model.layers.$l."
    $n1 = RmsNorm $x $data[$p + 'input_layernorm.weight']
    $q = Linear $n1 $C_D $data[$p + 'self_attn.q_proj.weight'] ($C_H * $C_HD)
    $k = Linear $n1 $C_D $data[$p + 'self_attn.k_proj.weight'] ($C_KV * $C_HD)
    $vv = Linear $n1 $C_D $data[$p + 'self_attn.v_proj.weight'] ($C_KV * $C_HD)
    $q = Rope $q $C_H
    $k = Rope $k $C_KV
    $a = Attention $q $k $vv
    $ao = Linear $a ($C_H * $C_HD) $data[$p + 'self_attn.o_proj.weight'] $C_D
    $hres = AddVec $x $ao
    $n2 = RmsNorm $hres $data[$p + 'post_attention_layernorm.weight']
    $g = Linear $n2 $C_D $data[$p + 'mlp.gate_proj.weight'] $C_F
    $u = Linear $n2 $C_D $data[$p + 'mlp.up_proj.weight'] $C_F
    $m = New-Object double[] ($C_T * $C_F)
    for ($i = 0; $i -lt $m.Length; $i++) { $m[$i] = ($g[$i] / (1.0 + [Math]::Exp(-$g[$i]))) * $u[$i] }
    $mo = Linear $m $C_F $data[$p + 'mlp.down_proj.weight'] $C_D
    $x = AddVec $hres $mo
    if ($l -eq 0) { $taps['l0_norm'] = $n1; $taps['l0_attn'] = $a; $taps['l0_out'] = $x }
}
$fn = RmsNorm $x $data['model.norm.weight']
$logits = Linear $fn $C_D $data['lm_head.weight'] $C_V

# ---- safetensors writer (header text by hand, floats via BitConverter) ----
function New-Safetensors([string]$path, [string]$header, [byte[]]$buffer) {
    $hb = [Text.Encoding]::UTF8.GetBytes($header)
    $pad = (8 - (($hb.Length) % 8)) % 8
    $hb = $hb + ([byte[]](,32 * $pad))
    $len = [BitConverter]::GetBytes([UInt64]$hb.Length)
    $all = New-Object System.Collections.Generic.List[byte]
    $all.AddRange([byte[]]$len); $all.AddRange([byte[]]$hb); $all.AddRange($buffer)
    [IO.File]::WriteAllBytes($path, $all.ToArray())
}
function Write-Tensors([string]$path, [string[]]$tn, [object[]]$tshape, [hashtable]$tv, [string]$dt) {
    $elem = if ($dt -eq 'F32') { 4 } else { 8 }
    $buf = New-Object System.Collections.Generic.List[byte]
    $entries = @()
    for ($i = 0; $i -lt $tn.Count; $i++) {
        $begin = $buf.Count
        foreach ($val in $tv[$tn[$i]]) {
            if ($dt -eq 'F32') { $buf.AddRange([BitConverter]::GetBytes([single]$val)) } else { $buf.AddRange([BitConverter]::GetBytes([double]$val)) }
        }
        $shp = ($tshape[$i] | ForEach-Object { "$_" }) -join ','
        $entries += ('"' + $tn[$i] + '":{"dtype":"' + $dt + '","shape":[' + $shp + '],"data_offsets":[' + $begin + ',' + $buf.Count + ']}')
    }
    $hdr = '{"__metadata__":{"format":"pt","note":"tigr_transformer fixture"},' + ($entries -join ',') + '}'
    New-Safetensors $path $hdr $buf.ToArray()
}

$wpath = Join-Path $dir 'tiny_decoder.safetensors'
Write-Tensors $wpath ($names.ToArray()) ($shapes.ToArray()) $data 'F32'

$epath = Join-Path $dir 'expected.safetensors'
$etv = @{ 'l0_norm' = $taps['l0_norm']; 'l0_attn' = $taps['l0_attn']; 'l0_out' = $taps['l0_out']; 'logits' = $logits }
Write-Tensors $epath @('l0_norm', 'l0_attn', 'l0_out', 'logits') @(@($C_T, $C_D), @($C_T, ($C_H * $C_HD)), @($C_T, $C_D), @($C_T, $C_V)) $etv 'F64'

$digest = (Get-FileHash $wpath -Algorithm SHA256).Hash.ToLower()
$blen = (Get-Item $wpath).Length
$zero = '0' * 64; $tok = 'a' * 64; $cfg = 'b' * 64
$json = @"
{
  "schema": "tann.model.manifest/1",
  "manifest_digest": "$zero",
  "model_id": "fixture.tiny_decoder",
  "version": "0.1.0",
  "family": "fixture",
  "architecture": "decoder_causal_v1",
  "artifact_key": {"model_id": "fixture.tiny_decoder", "version": "0.1.0", "weights_digest": "$digest",
                   "format": "safetensors", "tokenizer_digest": "$tok", "config_digest": "$cfg"},
  "format": "safetensors",
  "files": [
    {"role": "weights", "digest": "$digest", "byte_len": $blen, "media_type": "application/x-safetensors",
     "storage_dtypes": ["f32"]},
    {"role": "tokenizer", "digest": "$tok", "byte_len": 10, "media_type": "application/json", "storage_dtypes": []}
  ],
  "tokenizer": {"digest": "$tok", "kind": "bpe", "version": "1"},
  "config_digest": "$cfg",
  "dims": {"layers": $C_L, "hidden": $C_D, "heads": $C_H, "kv_heads": $C_KV, "head_dim": $C_HD, "vocab": $C_V, "max_context": 8},
  "tensor_limits": {"max_tensors": 32, "max_tensor_bytes": 4096, "max_rank": 8},
  "compute_dtype": "f32",
  "quantization": {"scheme": "none"},
  "required_ops": ["matmul"],
  "inference_support": "UNSUPPORTED",
  "training_support": "UNSUPPORTED",
  "lineage": {"parent_keys": [], "teacher_keys": [], "derivation": "original"},
  "license_ref": "license.mit",
  "source_provenance_ref": "prov.fixture",
  "approval_status": "imported",
  "resource_estimates": [],
  "tested_runtimes": [],
  "origin_id": "origin.local",
  "mutability": "immutable"
}
"@
[IO.File]::WriteAllText((Join-Path $dir 'manifest_tiny.json'), $json, (New-Object Text.UTF8Encoding($false)))
"tiny_decoder.safetensors bytes=$blen sha256=$digest tensors=$($names.Count)"
"expected.safetensors bytes=$((Get-Item $epath).Length) sha256=$((Get-FileHash $epath -Algorithm SHA256).Hash.ToLower())"
$row = @(); for ($j = 0; $j -lt $C_V; $j++) { $row += ('{0:R}' -f $logits[$j]) }
"logits[t=0] = " + ($row -join ' ')
