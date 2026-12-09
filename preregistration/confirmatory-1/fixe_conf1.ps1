# #1233 confirmatory runs (PREREG.md, amendment of 9 Dec 2026), on the desktop.
# Run twice, side by side: -Role cpu and -Role gpu. Each role keeps its own log and waits
# on the other's "END <step> exit 0" lines where it needs the other's output.
#   cpu: quantize the missing substitutes, hash every model file, then, family by family,
#        the CPU reference (pair A: logprobs of each CUDA set's candidates, text scores for
#        the drift) and the CPU node (pair B: answers and their top 20).
#   gpu: the CUDA node (pair A: the four files' answers and top 20), the forgers' views
#        (claimed Q8_0 prefilled on the Q4_K_M and Q4_K_S answers), and the CUDA reference
#        of pair B.
# Nothing measures before conf1\FROZEN.txt exists (the freeze is published first).
# Below normal priority, resumable (a step whose END line says exit 0 is skipped), keeps
# the machine awake. Logs: noise\vps\conf1\run_cpu.log, run_gpu.log
param([Parameter(Mandatory)][ValidateSet('cpu', 'gpu')][string]$Role, [switch]$Smoke)
# -Smoke: 3 step 1 prompts (noise\prompts.txt), in no audit corpus, Qwen 0.5B only, its own
# folder (vps\conf1_smoke), no freeze needed. Checks the chain, measures nothing.
$ErrorActionPreference = 'Continue'
$N = 'C:\Users\VIRGILE\Projets\mesh-llm-lab\noise'
$O = if ($Smoke) { "$N\vps\conf1_smoke" } else { "$N\vps\conf1" }
$M = 'C:\Users\VIRGILE\Projets\mesh-llm-lab\models-dl'
$Q = "$M\conf1"
New-Item -ItemType Directory -Force $O, $Q | Out-Null
$logs = @{ cpu = "$O\run_cpu.log"; gpu = "$O\run_gpu.log" }
$log = $logs[$Role]
$cpu = "$N\build-cpu\bin\llama-noise-genscore.exe"
$gpu = "$N\build-cuda13\bin\llama-noise-genscore.exe"
$quant = "$N\build-cpu\bin\llama-quantize.exe"
$py = 'C:\Users\VIRGILE\AppData\Local\Programs\Python\Python314\python.exe'
$prompts = "$O\prompts300.txt"
$gen = @('--temp', '0.7', '--seed', '1233', '--max', '200')

$families = [ordered]@{
    q25 = [ordered]@{
        q8 = "$M\audit\qwen2.5-0.5b-instruct-q8_0.gguf"; q6 = "$Q\qwen2.5-0.5b-instruct-q6_k.gguf"
        q4m = "$M\audit\qwen2.5-0.5b-instruct-q4_k_m.gguf"; q4s = "$Q\qwen2.5-0.5b-instruct-q4_k_s.gguf" }
    g4 = [ordered]@{
        q8 = "$M\gemma4\gemma-4-E4B-it-Q8_0.gguf"; q6 = "$M\gemma4\gemma-4-E4B-it-Q6_K.gguf"
        q4m = "$M\gemma4\gemma-4-E4B-it-Q4_K_M.gguf"; q4s = "$Q\gemma-4-E4B-it-Q4_K_S.gguf" }
    l31 = [ordered]@{
        q8 = "$M\llama31-8b\Meta-Llama-3.1-8B-Instruct-Q8_0.gguf"; q6 = "$M\llama31-8b\Meta-Llama-3.1-8B-Instruct-Q6_K.gguf"
        q4m = "$M\llama31-8b\Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"; q4s = "$M\llama31-8b\Meta-Llama-3.1-8B-Instruct-Q4_K_S.gguf" }
}
if ($Smoke) { $families.Remove('g4'); $families.Remove('l31') }
$quantize = @(
    @("$M\audit\qwen2.5-0.5b-instruct-fp16.gguf", $families.q25.q6, 'Q6_K'),
    @("$M\audit\qwen2.5-0.5b-instruct-fp16.gguf", $families.q25.q4s, 'Q4_K_S'),
    @("$M\gemma4\gemma-4-E4B-it-BF16.gguf", $families.g4.q4s, 'Q4_K_S')
)

Add-Type -Namespace Audit -Name PowerConf1 -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
[void][Audit.PowerConf1]::SetThreadExecutionState([uint32]'0x80000001')

function Done($name, $which = $log) { (Test-Path $which) -and (Select-String -Path $which -SimpleMatch "END $name exit 0" -Quiet) }
function Note($text) { "$(Get-Date -Format s) $text" | Add-Content $log }
function Run($name, $exe, [string[]]$arguments) {
    Note "START $name"
    $p = Start-Process -FilePath $exe -ArgumentList $arguments -NoNewWindow -PassThru `
        -RedirectStandardOutput "$O\$name.out" -RedirectStandardError "$O\$name.err"
    $null = $p.Handle
    try { $p.PriorityClass = 'BelowNormal' } catch {}
    $p.WaitForExit()
    Note "END $name exit $($p.ExitCode)"
    return $p.ExitCode
}
function Step($name, $exe, [string[]]$arguments) {
    if (Done $name) { return $true }
    $code = Run $name $exe $arguments
    if ($code -ne 0 -and ($arguments -contains '-ngl') -and $arguments[[array]::IndexOf($arguments, '-ngl') + 1] -eq '99') {
        $i = [array]::IndexOf($arguments, '-ngl'); $arguments[$i + 1] = '28'
        $code = Run $name $exe $arguments
    }
    return ($code -eq 0)
}
function Py($name, [string[]]$arguments) {
    if (Done $name) { return }
    Note "START $name"
    & $py -I @arguments 2>&1 | Add-Content $log
    Note "END $name exit $LASTEXITCODE"
}
function WaitFor($name, $which, [int]$hours = 14) {
    $deadline = (Get-Date).AddHours($hours)
    while (-not (Done $name $which)) {
        if ((Get-Date) -gt $deadline) { Note "GAVE UP waiting for $name"; return $false }
        Start-Sleep 20
    }
    return $true
}
# Node side of one answer set: answers, the node's own top 20, candidates for the reference.
function NodeSet($exe, $ngl, $model, $base, [switch]$NoGen) {
    if (-not $NoGen) {
        if (-not (Step "${base}_gen" $exe (@('gen', '-m', $model, '-p', $prompts, '-o', "$O\${base}_gen.jsonl") + $gen + @('-ngl', $ngl, '-t', '8')))) { return }
    }
    if (-not (Step "${base}_view20" $exe @('score', '-m', $model, '-i', "$O\${base}_gen.jsonl", '-o', "$O\${base}_view20.jsonl", '--top', '20', '-ngl', $ngl, '-t', '8'))) { return }
    Py "${base}_cand" @("$N\add_cand.py", 'view', "$O\${base}_view20.jsonl", "$O\${base}_gen.jsonl", "$O\${base}_cand_in.jsonl")
}

if ($Role -eq 'cpu') {
    foreach ($qz in $quantize) {
        if (-not $qz[1]) { continue }
        $name = 'quantize_' + [System.IO.Path]::GetFileNameWithoutExtension($qz[1])
        if (-not (Test-Path $qz[1])) { $null = Step $name $quant @($qz[0], $qz[1], $qz[2], '8') }
    }
    if (-not (Done 'manifest')) {
        Note 'START manifest'
        $rows = foreach ($f in $families.Keys) { foreach ($k in $families[$f].Keys) {
            $file = Get-Item $families[$f][$k]
            [ordered]@{ family = $f; role = $k; file = $file.Name; bytes = $file.Length
                sha256 = (Get-FileHash -Algorithm SHA256 $file.FullName).Hash.ToLower() } } }
        $rows | ConvertTo-Json | Set-Content -Encoding utf8 "$O\manifest_conf1.json"
        Note 'END manifest exit 0'
    }
}
if ($Smoke -and -not (Test-Path $prompts)) {
    # The step 1 prompts of noise\prompts.txt, in no audit corpus.
    $lines = Get-Content "$N\prompts.txt" -TotalCount 3 -Encoding UTF8
    [System.IO.File]::WriteAllLines($prompts, [string[]]$lines)
}
while (-not $Smoke -and -not (Test-Path "$O\FROZEN.txt")) { Start-Sleep 30 }
if (-not (Test-Path $prompts)) { Note 'STOP: prompts300.txt missing'; exit 1 }

if ($Role -eq 'gpu') {
    $null = WaitFor 'manifest' $logs.cpu
    foreach ($f in $families.Keys) {
        foreach ($k in $families[$f].Keys) { NodeSet $gpu '99' $families[$f][$k] "${f}_${k}_A" }
        foreach ($k in 'q4m', 'q4s') {
            # The forger: the cheap quant's answers, the claimed file's top 20 over them.
            $base = "${f}_fq${k}_A"
            if (Done "${f}_${k}_A_gen") {
                if (-not (Test-Path "$O\${base}_gen.jsonl")) { Copy-Item "$O\${f}_${k}_A_gen.jsonl" "$O\${base}_gen.jsonl" }
                NodeSet $gpu '99' $families[$f].q8 $base -NoGen
            }
        }
    }
    # Pair B's reference: the claimed file on CUDA, once the CPU node's candidates exist.
    foreach ($f in $families.Keys) {
        if (-not (WaitFor "${f}_q8_B_cand" $logs.cpu)) { continue }
        $null = Step "${f}_q8_B_lpref" $gpu @('score', '-m', $families[$f].q8, '-i', "$O\${f}_q8_B_cand_in.jsonl", '-o', "$O\${f}_q8_B_lpref.jsonl", '-ngl', '99', '-t', '8')
    }
}

if ($Role -eq 'cpu') {
    foreach ($f in $families.Keys) {
        $ref = $families[$f].q8
        # Pair A's reference: every CUDA set, then the text scores for the drift.
        foreach ($k in 'q8', 'q6', 'q4m', 'q4s', 'fqq4m', 'fqq4s') {
            $base = "${f}_${k}_A"
            if (-not (WaitFor "${base}_cand" $logs.gpu)) { continue }
            $null = Step "${base}_lpref" $cpu @('score', '-m', $ref, '-i', "$O\${base}_cand_in.jsonl", '-o', "$O\${base}_lpref.jsonl", '-ngl', '0', '-t', '8')
        }
        foreach ($k in 'q8', 'fqq4m', 'fqq4s') {
            $base = "${f}_${k}_A"
            if (Done "${base}_cand" $logs.gpu) {
                $null = Step "${base}_score" $cpu @('score', '-m', $ref, '-i', "$O\${base}_gen.jsonl", '-o', "$O\${base}_score.jsonl", '-ngl', '0', '-t', '8')
            }
        }
        # Pair B's node: the claimed file on CPU.
        NodeSet $cpu '0' $ref "${f}_q8_B"
    }
}
Note 'DONE'
[void][Audit.PowerConf1]::SetThreadExecutionState([uint32]'0x80000000')
