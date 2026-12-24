# The method

Meshes collide as they are: no convex pieces, no distance fields, no simplified shapes, no special cases per shape.
There is one kind of ray, one kind of contact and one solver. Everything that happens in a step runs in compute shaders.

## In one prompt

> Build a rigid body engine on the GPU in which meshes collide directly, using hardware ray queries in compute
> shaders. Once per shape, spread 256 sample points over the surface (corners, sharp edges, then faces). Each has a
> position `s`, an outward normal `n` and a start depth `d`: the largest depth for which every point `s - t*n`, `t <=
> d`, is still at least `0.8*t` away from the whole surface, and at most half the way through. In every 1/120 s step:
> (1) write one instance per body and rebuild the top level structure; (2) for every awake body and sample, trace a
> ray from `s - d*n` along `n`, of length `d` + 5 mm plus the motion of the step where that points outwards, back
> faces culled, hits on the body itself ignored; the signed gap is `dot(sample - hit, normal of the hit face)`; (3)
> per body, group the hits by partner and direction (within about 50 degrees), growing the groups around last step's
> patches first, keep at most four points per group (the outermost ones and the deepest) and carry over their
> impulses; (4) solve in four substeps with soft contacts, each followed by a relax pass, friction on two tangents, 16
> graph colours, clashes inside a colour handled by splitting the mass, velocities in 32-bit fixed point so that
> impulses add up atomically; (5) put resting bodies to sleep, and for fast bodies follow the inner ray ends along the
> step's motion and move out along the wall's normal what got behind a wall.

The rest of this page is the detail that makes it work.

## Once per shape (`src/shape.h`)

- The mesh must be closed, with faces outwards. Mass, centre and inertia are integrals over its triangles. Vertices are
  stored in the frame of the centre of mass and the principal axes.
- The bottom level structure is built once and never changes.
- Samples: corners where sharp convex edges meet, points along those edges (both with averaged normals), a row of face
  points just beside each edge, then evenly spread face points (Poisson disk; thin parts get a finer spacing). The disk
  radius is found by bisection so that the total comes out right. Corners and edges get three quarters of the samples at
  most; a very detailed model would otherwise have none left for its faces.
- Start depth: walk inwards from `s` while `distance(s - t*n, surface) >= eta * t`, with `eta` 0.8 for faces and 0.5 for
  edges and corners (less where the angle is too sharp for that), but never past the middle of the way through. The ray
  then starts near the medial axis, and `s` is close to being the nearest surface point for everything on it. So whatever
  enters the body near `s` is hit by this ray. In a thin sheet all rays start exactly in the middle, so when it sinks a
  little into the floor both sides feel the same overlap, and it lies still.
- Models from elsewhere are often shells inside shells, and rays that start between two skins are only millimetres long.
  So closed hollows are filled first (`src/import.cpp`): pour water around the model on a grid of 96 cells and drop the
  faces that only border dry space.
- Drop samples whose ray would start outside the body. A single one of them keeps an object from ever settling.
- Order the samples farthest point first, so that any prefix is an even, coarser set.

## Every step (dt = 1/120 s)

1. **Instances** (`prepare.comp`). One per body, with the body index as custom index. Triangle culling is off for static
   ones, so any triangle soup works as scenery. The top level structure is rebuilt from scratch, in fast build mode.
2. **Rays** (`trace.comp`). With `mv = (v + cross(w, R*s)) * dt`: from `x + R*(s - n*d)` to `x + R*(s + 0.005*n)`, plus
   `mv` if it points outwards. Closest hit, opaque, back faces culled. Skip hits on the body itself, between two resting
   bodies, or between parts that ignore each other. Skip grazing hits (cosine under 0.2).
   - Store the lever arm, the partner, both normals, the gap vector `sample - hit` and the sample number.
   - Static faces seen from behind: if the scenery is closed, the start point is already inside it, so push out through
     that face. If it is open, turn the normal around.
   - Thin parts have short rays, and what comes at 10 m/s moves 8 cm per step. Whoever comes closer fast announces its
     speed, and for the next two steps the other side's rays reach out that much further.
   - One extra ray per awake body, 3 m straight up from the centre. If it sees the back of closed scenery, the body was
     knocked into the ground and is lifted out.
   - 64 rays per workgroup. Each workgroup counts its hits with a bit mask and reserves its range with one atomic add.
3. **Patches** (`reduce.comp`), one invocation per body.
   - Direction of a hit: the partner's face normal, blended with the own normal where the own surface is flat.
   - First go through last step's patches in the same order. A hit joins if the partner is the same and the directions
     agree (dot product above 0.62). What is left forms new groups, each seeded by the deepest hit that is left.
   - The flatter side decides the normal: average both sides' normals, weighted by how well each side agrees with itself.
   - Keep the four extremes along the diagonals of two axes that are fixed to the body, with a bonus for depth, and the
     deepest hit if none of the four is as deep. Axes fixed to the world would make the choice flicker.
   - The contact point sits halfway between the two surfaces.
   - Impulses go to the point with the same sample number. What is left over is spread across the new points.
   - Both bodies shoot at each other and each makes its own patches. They need no matching.
   - Two things that got stuck inside each other push apart on opposite sides at once. No motion can satisfy both sides;
     they would press harder and harder until one shoots out. So find the small move and turn that suits all contacts with
     that partner best (ten Jacobi steps), and forgive the overlap that is left after it.
4. **Colours** (`color.comp`). A patch claims a colour with an atomic OR in both bodies' masks, or keeps last step's one.
   After a few tries it accepts a clash. Clashes are counted per body and colour.
5. **Solver** (`warm`, `solve`, `joint`, `force`, `move`). Four substeps of `h = dt/4`: gravity and warm start, joints,
   contacts colour by colour, move, then joints and contacts once more without position correction (relax).
   - Soft contact: `o = 2*pi*40 Hz`, `z = 10`, `a1 = 2*z + h*o`, `a2 = h*o*a1`, `a3 = 1/(1 + a2)`. Position bias `o/a1 * gap`,
     mass scale `a2*a3`, impulse scale `a3`. For a positive gap the bias is `gap/h`, without softness.
   - An overlap is pushed out at 0.3 m/s plus the speed at which the two were closing in, never above 3 m/s. A thin part
     can slip between two rays and then be seen all at once; without this limit it would make a resting pile jump.
   - A contact that carries more than 25 times the weight it moves gets a stiffer spring. The same goes for joints.
   - Friction on two tangents, limited together to `mu * normal impulse`, solved before the normal part.
   - Mass splitting: if a body has `k` patches in the current colour, compute with `k` times its inverse mass and
     inertia, and apply the result with the real ones.
   - Velocities are 32-bit integers in units of 2^-20 m/s. Impulses are added with integer atomics: no locks, and the
     order does not matter.
   - After the last substep: bounce, gyroscopic term, sleep timer.
6. **Sleep.** After 0.5 s below 3 cm/s. A sleeper has no inverse mass in the solver and moves no more. Three things
   keep a pile of sleepers from stirring itself up again, and keep them from acting like rocks:
   - *They keep their contacts.* A sleeper next to an awake body keeps shooting, or the awake one would lose half of its
     contacts. All others hand their patches on from step to step, with the impulses in them. When one side wakes, those
     patches count again in that same step (`rouse.comp`), so it wakes with the weight already on it and nothing sags.
   - *A touch alone wakes nobody.* It has to come closer at more than 3 cm/s or carry weight while it moves. A sleeper
     also wakes when a contact that carried it is gone.
   - *A blow wakes them in time*, before the solver runs (`wake.comp`, between the rays and the contacts). A ray that
     meets a sleeper at more than 8 cm/s calls it, every eighth ray of a body faster than 1 m/s looks three steps ahead,
     and a call passes on to the neighbours, one body per step, for up to three steps.
7. **Stop** (`stop.comp`). Bodies that moved by more than a quarter of their smallest half size: trace the way of every
   ray start point through the step against static scenery. What got behind a face is moved back out along the face's
   normal, and keeps its motion along the wall. Samples that face away from the wall count only if they came from afar
   and went deep, because in a thin part they start just above the skin that already lies on the floor.

## Joints

Ball, hinge and weld joints, with cone and twist limits and friction, are soft constraints like the contacts. They are
coloured once on the CPU. A joint that was torn wide open closes at 5 m/s at most, not with a bang.

## Sand, water, cloth, jelly (`src/particles.cpp`)

- Position based particles in the same substeps. A hash grid finds neighbours; corrections are averaged.
- Once per step, each particle looks for nearby triangles: a ray along its motion, five around it, one to last step's
  triangle, one along the motion relative to the nearest moving body, and one to get out of a body it is in. The best
  few triangles are kept, and the substeps measure the exact distance to them.
- On the last iteration, the particle's way since the start of the step is traced as seen from each moving body near it.
  If it crosses the body's surface, the particle goes back to that side and keeps that triangle. Without this, fast
  heads fell through a trampoline.
- Sand: a grain counts the ones below it as heavier, so that a tall heap carries itself, but only while they are not
  rising. Grains that were squeezed together ease apart at 0.25 m/s at most.
- Water: position based fluid with a little cohesion. The picture shows it as one smooth body: a camera ray first meets
  enlarged beads, then steps on to the surface, one bead radius away from the average place of the beads around it.
- Cloth: distance constraints with coarser levels on top.
- Jelly: overlapping regions that each keep their shape.

## Breaking (`src/fracture.h`)

Bodies are cut into Voronoi pieces in advance. The pieces wait unseen. When the push on the body exceeds its strength,
they take its place on the GPU, with its motion, and with extra speed near the blow. Every cut is closed with a flat cap,
and the caps must be complete: with one missing triangle the next cut goes wrong, and with it the mass and the centre.

## What we learned on the way

- 64 rays per body are too few, 256 are enough, and more change little. Detail finer than the sample spacing is still
  felt, because the partner shoots as well.
- Calm piles need steady contacts more than exact ones: old patches first, points chosen in the body's own axes, impulses
  matched by sample number.
- Position correction without the relax pass turns into speed, and piles boil.
- Going back in time to the first touch, the textbook way to stop fast bodies, makes them stick: a thin fish on the floor
  was put back in every step while it kept its speed. Whatever lay on it believed it was moving out of the way, and sank
  in. Moving out along the wall's normal has none of this.
- A speed limit for easing apart has to hold for the whole grain, not for each of its contacts. In a column of sand every
  layer adds its share: 41 layers shot up at 10 m/s.
- A sleeper that forgets the pushes on it wakes its neighbours, and they wake it: half the pile never rests.
- Whatever moves a body from outside, like the mouse or a new gravity, must wake it first, or a sleeper ignores it.
- Inactive instances are fine on real hardware, but Mesa's software driver then loses others. There they are parked far
  below the ground.

## On Apple silicon

Not built or tested by us. Apple's M chips trace rays in hardware since the M3. The quick way is the test version of
MoltenVK that the README describes: this code is ready for it, and all shaders already translate to Metal. A native engine
can do all of the above from compute kernels:

- `rayQueryEXT` becomes an `intersector` or `intersection_query` with `triangle_data` and `instancing`, back faces culled.
- Bottom and top level become primitive and instance acceleration structures. Metal's indirect instance descriptors can
  be written by the GPU, as `prepare.comp` does. Turn triangle culling off on the static ones.
- Buffer addresses become `gpuAddress` pointers in one argument buffer. `src/shared.h` holds every struct in scalar
  layout, so use `packed_float3`.
- Indirect dispatches exist one to one. The integer atomics are plain 32-bit ones.
- Memory is shared, so uploads and read-backs need no staging copies.
- Order of work: `prepare`, `trace`, `reduce`, `color`, `warm`, `solve`, `force`, `move`, then test with the scenes
  `stack`, `jenga` and `pile`. Joints, the stop pass, particles and breaking come after that.
