# Physics engine: meshes that collide as they are

A real-time rigid body engine that runs on the graphics card (Vulkan compute with hardware ray tracing, C++20), with a
demo window and a command line bench. Any closed mesh is its own collision shape. [ALGORITHM.md](ALGORITHM.md) explains
the method on one page, enough to build it again from scratch.

![Twelve scenes: monkey heads, robots, water, glass, sand, an hourglass, palaces, jelly, cloth, a wrecking ball](docs/scenes.jpg)

It is an independent attempt to reach the results that Olivier St-Laurent shows on
[his channel](https://www.youtube.com/@olivierstlaurent). He has said that his engine finds collisions with the ray tracing
hardware. How it does that in detail is not public, so the details here were worked out separately. This project has no
connection to him and contains none of his code.

## Speed

One step of 1/120 s on a laptop (NVIDIA RTX 5060 Laptop, 75 W). To run live, a step has to stay below 8.33 ms.

| Everything moving at once | Time per step |
|---|---|
| 24,000 monkey heads of 3,936 triangles, 256 rays each | 6.6 ms |
| 2,300 ragdoll robots: 34,500 parts, 32,200 joints | 6.4 ms |
| 281,250 grains of sand | 6.3 ms |
| 100,000 monkey heads, 192 rays each | 26 ms, so not live |

## Run

You need a graphics card with hardware ray tracing (NVIDIA RTX, AMD RX 6000 or newer, Intel Arc) and a current driver.
The program picks the fastest card by itself; `--gpu 0` or `--gpu 1` chooses one.

| Control | What it does |
|---|---|
| Right drag, W A S D Q E | look around, fly (Shift: faster) |
| Left drag | grab an object |
| Space, or a left click on nothing | throw the selected object |
| Ctrl + left | rapid fire |
| 1 / 2 | pour sand / water |
| P, O, R | pause, one step, restart |
| F1 | panels on, small or off |
| F11 | full screen on or off |
| Drop a file on the window | a .glb, .gltf, .obj or .stl model becomes something to throw, a pile or scenery |

Every `.glb` file in the folder `models`, next to the program or one level up, joins the scene "Everyday things".

Useful options: `--scene pile --n 24000`, `--size 1920 1080`, `--model file`, `--heads` (your models replace the monkey
heads), `--shot picture.png --after 3`, `--video clip.mp4 --secs 8 --ffmpeg ffmpeg.exe`, `--bench 8 --log times.txt`, `--beads` (water as
the beads it is made of). When a scene is too heavy for 60 pictures per second, the program traces fewer pixels and fills in the rest
from earlier pictures; `--res 1` keeps the full resolution.
Scenes: pile, giant, mix, court, tori, handle, bowls, jenga, bullets, net, bridge, wreck, robots, glass, tower, houses, sand,
hourglass, water, cloth, tramp, jelly and a few small test scenes.

`headless pile n=24000 max=32768 rays=256 T=4 rep=1` runs a scene without a window and prints overlaps, joint gaps and
timings. `max` is the room for bodies, `parts` the room for grains. `watch=1` looks at every step for joints that open and
for things that dart off from rest.

## Build

CMake 3.20 or newer, a C++20 compiler (MSVC 2022, GCC 12, Clang 15) and `glslangValidator` on the path. It is part of the
Vulkan SDK; on Debian and Ubuntu it is in the package `glslang-tools`.

    cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
    cmake --build build

The libraries (Vulkan-Headers, volk, glfw, imgui, stb, cgltf) come from `../third_party` if that folder is there. Otherwise
CMake downloads them from GitHub. The shaders are compiled into the program, so the result is a single file.

## On a Mac with Apple silicon: prepared, not tried yet

Apple's graphics chips trace rays in hardware since the M3. MoltenVK, which brings Vulkan to the Mac, does not pass that on
yet, but a proposed version does: [pull request 2771](https://github.com/KhronosGroup/MoltenVK/pull/2771), not merged so far.
The engine is ready for it: Khronos' own translator turns all its shaders into Metal without an error, and the program looks
for the driver in the current folder. It has not run on a Mac yet, so expect to repair something.

Know what you build: nobody at Khronos has accepted this version yet, and its script fetches the shader translator from the
copy of the proposal's author (github.com/dttdrv/SPIRV-Cross), not from Khronos. Look it over first, or wait for the merge.
With Xcode and Homebrew:

    brew install cmake ninja glslang
    git clone https://github.com/KhronosGroup/MoltenVK && cd MoltenVK
    git fetch origin pull/2771/head && git checkout c7496b0482c1dcf349001b335207001d647b3308
    export CMAKE_POLICY_VERSION_MINIMUM=3.5
    ./fetchDependencies --macos && make macos

Then build the engine as above and copy `Package/Latest/MoltenVK/dynamic/dylib/macOS/libMoltenVK.dylib` from MoltenVK's
folder into the folder `build`. Start from there: first `./headless stack`, which only prints numbers, then
`./UltimatePhysics`. If the driver stops with a memory error, `export MVK_CONFIG_USE_MTLHEAP=0` may help.

## Where things are

| File | Content |
|---|---|
| `src/shape.h` | mass, sample points, start depths |
| `src/physics.cpp`, `src/shared.h` | the order of work in a step, buffers, all data layouts |
| `shaders/prepare, trace, wake, reduce, rouse, color` | instances, rays, waking, patches, contacts of sleepers, colours |
| `shaders/warm, solve, joint, force, move, stop` | the solver |
| `src/particles.cpp`, `shaders/p*.comp` | sand, water, cloth, jelly |
| `src/fracture.h` | cutting bodies into pieces |
| `src/import.cpp` | reading models, making them solid |
| `src/scenes.cpp`, `src/models.h` | the scenes and the shapes built by code |
| `src/render.cpp`, `shaders/render, temporal, atrous, post` | the path traced picture |
| `src/main.cpp`, `src/headless.cpp` | the demo window, the bench |
| `tools/make_videos.ps1` | films every scene, or times it with `-Bench` |

The models in `models/` and the monkey head are CC0, see `models/README.txt`. The notices of the libraries are in
`LICENSES.txt`.
