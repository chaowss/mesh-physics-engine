# Records the showreel: every clip runs in the demo window at a fixed 1/60 s per frame, then the clips are joined.
#   .\make_videos.ps1 -Exe ..\build\UltimatePhysics.exe -Ffmpeg C:\tools\ffmpeg.exe -Out C:\videos [-Only pile,glass] [-Bench] [-Cool 68] [-Join]
# -Bench runs the same scenes live instead and writes one line of averages per scene to bench_live.txt.
# -Cool waits before each clip until the graphics chip is below that temperature. -Join only joins the clips that are there.
param([string]$Exe = "$PSScriptRoot\..\build\UltimatePhysics.exe", [string]$Ffmpeg = "ffmpeg.exe", [string]$Out = "videos", [string[]]$Only = @(), [switch]$Bench, [switch]$Join, [int]$Cool = 0, [string]$Codec = "-c:v h264_nvenc -preset p7 -rc vbr -cq 19 -b:v 0")
$clips = @(
  @{ n = 'giant';     s = 10; a = '--scene giant --n 9000 orbit=7 ex2=4.5 ey2=6.5 ez2=11 ax2=0 ay2=3 az2=0';     c = '9,000 heads rain on a giant one';     d = 'The big head is scenery: any mesh will do, as it comes' }
  @{ n = 'pile';      s = 10; a = '--scene pile --n 24000 orbit=5 ex2=6 ey2=14 ez2=10.5 ay2=1.2 --fire 0.45 --shape 3 --thsize 1.1 --speed 24 --density 4000 fy=24 fr=4'; c = '24,000 monkey heads'; d = '94 million triangles, mesh against mesh. Then iron balls fall into them' }
  @{ n = 'court';     s = 9;  a = '--scene court --n 24000 --skip 1.1 ex2=0.5 ey2=12 ez2=10 ax2=0 ay2=2.2 az2=-2'; c = '24,000 heads fill a courtyard';   d = 'The building is one static mesh, used as it is' }
  @{ n = 'robots';    s = 8;  a = '--scene robots --n 2300 orbit=4 ex2=4.4 ey2=3.4 ez2=6.4 ax2=0 ay2=0.6 az2=-1';                                          c = '2,300 ragdoll robots';                d = '34,500 parts, 32,200 joints' }
  @{ n = 'water';     s = 9;  a = '--scene water --n 100000 grain=0.01 --fire 0.33 --shape 3 --thsize 0.11 --speed 4 --density 2500 fx=-0.4 fy=1.8 fr=0.3'; c = 'Water from 100,000 beads'; d = 'Light heads float, heavy ones sink. Then balls fall in' }
  @{ n = 'houses';    s = 8;  a = '--scene houses --n 14 orbit=5 ex=13 ey=10 ez=17.5 ax=0 ay=9 az=0 ex2=8.5 ey2=6 ez2=12 ax2=0 ay2=1.2 az2=0';                                            c = 'Whole palaces as loose objects';      d = '84,000 triangles each, arcades and all' }
  @{ n = 'glass';     s = 8;  a = '--scene glass rate=480 slow=0.25 orbit=2';                                  c = 'Shattering glass, 4x slow motion';    d = 'Pieces are cut in advance and wake up on the GPU at the blow' }
  @{ n = 'mix';       s = 8;  a = '--scene mix --n 3000 orbit=6 ex2=2.6 ey2=3.6 ez2=4 ax2=-0.4 ay2=0.9 az2=-0.4';   c = 'Any mesh from a file';                d = 'Cameras, lanterns, bottles, boom boxes: up to 94 loose parts each' }
  @{ n = 'sand';      s = 8;  a = '--scene sand --n 281250 grain=0.005 --fire 0.45 --shape 3 --thsize 0.18 --speed 2 --density 900 fy=2.2 fr=0.35';                                      c = '281,250 grains of sand';              d = '10 mm across, pushing the monkeys and being pushed' }
  @{ n = 'hourglass'; s = 7;  a = '--scene hourglass';                                                         c = 'Hourglass';                           d = '40,000 grains against one glass mesh' }
  @{ n = 'tower';     s = 7;  a = '--scene tower --n 8 ex2=-5.5 ey2=3.6 ez2=8 ax2=0.5 ay2=0.9 az2=0';          c = 'Knocking out the ground floor';       d = 'Columns and floors shatter when the load gets too high' }
  @{ n = 'jelly';     s = 7;  a = '--scene jelly --n 60 orbit=5';                                              c = 'Sixty jellies';                       d = '' }
  @{ n = 'cloth';     s = 5;  a = '--scene cloth res=128 orbit=8';                                             c = 'Cloth';                               d = '16,641 nodes over a monkey head' }
  @{ n = 'tramp';     s = 6;  a = '--scene tramp';                                                             c = 'Trampoline';                          d = 'The way of every node is checked against every body near it' }
  @{ n = 'wreck';     s = 7;  a = '--scene wreck';                                                             c = 'Wrecking ball';                       d = 'The chain is eleven steel links hooked into each other' }
  @{ n = 'bridge';    s = 6;  a = '--scene bridge orbit=4';                                                    c = 'Rope bridge';                         d = 'Joints and contacts share one solver' }
  @{ n = 'net';       s = 6;  a = '--scene net orbit=-4';                                                      c = 'Rope net';                            d = '312 ropes, 169 knots, 628 joints' }
  @{ n = 'handle';    s = 6;  a = '--scene handle';                                                            c = 'A bucket swinging on a hook';         d = 'Handle and hook touch as meshes, the monkeys ride inside' }
  @{ n = 'jenga';     s = 7;  a = '--scene jenga --fire 0.35 --speed 16 --thsize 0.3 --density 3000 --shape 3 fx=6 fy=1.9 fz=-1.5 gy=1.75 gx=0 gz=0'; c = 'A stack that stands still';          d = '... until it is hit' }
  @{ n = 'bullets';   s = 5;  a = '--scene bullets';                                                           c = '40 m/s into a 5 cm wall';             d = 'Rays look ahead one step, so nothing tunnels' }
  @{ n = 'bowls';     s = 5;  a = '--scene bowls --n 9 orbit=10';                                              c = 'Bowls land inside bowls';             d = '' }
  @{ n = 'tori';      s = 5;  a = '--scene tori --n 6 orbit=10';                                               c = 'Rings on a pole';                     d = 'Holes are holes: no convex pieces, no distance fields' }
  @{ n = 'robots500'; s = 7;  a = '--scene robots --n 500 orbit=4 ex2=2.4 ey2=2.4 ez2=3.8 ax2=0 ay2=0.6 az2=0';                                           c = '500 ragdoll robots';                  d = '7,500 parts, 7,000 joints' }
  @{ n = 'huge';      s = 8;  a = '--scene pile --n 100000 --rays 192 --max 110000 orbit=5 ex2=11 ey2=21 ez2=17 ay2=2 --fire 0.4 --shape 3 --thsize 1.8 --speed 26 --density 4000 fy=36 fr=6'; c = '100,000 monkey heads'; d = 'Not live: while all of them move, a step takes this laptop three times too long' }
)
New-Item -ItemType Directory -Force $Out | Out-Null; $Out = (Resolve-Path $Out).Path; $Exe = (Resolve-Path $Exe).Path
if ($Join) { $clips = $clips | Where-Object { Test-Path "$Out\$($_.n).mp4" } } elseif ($Only.Count) { $clips = $clips | Where-Object { $Only -contains $_.n } }
foreach ($k in $clips) {
  if ($Join) { break }; while ($Cool -and [int](nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader) -gt $Cool) { Start-Sleep 5 }  # a laptop needs a rest between clips
  $common = "$($k.a) --size 1920 1080"
  if ($Bench) { $arg = "$common --ui 1 --bench $($k.s) --log `"$Out\bench_live.txt`"" }
  else { $arg = "$common --ui 1 --uiscale 1.5 --video `"$Out\$($k.n).mp4`" --secs $($k.s) --ffmpeg `"$Ffmpeg`" --codec `"$Codec`" --caption `"$($k.c)`""; if ($k.d) { $arg += " --sub `"$($k.d)`"" } }
  $t = Get-Date; $p = Start-Process -FilePath $Exe -ArgumentList $arg -PassThru -Wait; "{0,-10} exit {1}, {2:n0} s" -f $k.n, $p.ExitCode, ((Get-Date) - $t).TotalSeconds
  if (-not $Bench -and (Test-Path "$Out\$($k.n).mp4")) { $st = [int][math]::Floor($k.s * 60 / 9); & $Ffmpeg -y -loglevel error -i "$Out\$($k.n).mp4" -vf "select=eq(mod(n\,$st)\,$($st - 3)),scale=640:-2,tile=3x3" -frames:v 1 -q:v 4 "$Out\sheet_$($k.n).jpg" }
}
if ($Join -or (-not $Bench -and -not $Only.Count)) {
  $list = "$Out\list.txt"; $clips | ForEach-Object { "file '$($_.n).mp4'" } | Set-Content -Encoding ascii $list
  & $Ffmpeg -y -loglevel error -f concat -safe 0 -i $list -c copy "$Out\showreel.mp4"; "showreel: {0:n1} MB" -f ((Get-Item "$Out\showreel.mp4").Length / 1MB)
}
