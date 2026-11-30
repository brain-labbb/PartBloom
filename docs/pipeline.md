# PartBloom pipeline (TRELLIS version)

Entry point: `partbloom/run.py`. Defaults: `partbloom/configs/default.json`.

From one object image, PartBloom produces a 3D asset split into functional parts. Each part is a separate
closed mesh with a semantic name, a parent, a motion type and a texture. Both the visible shape and the
hidden structure (drawer boxes, the cavity behind a door, ...) are built.

```
input image
  │
  ├─ 1. TRELLIS reconstruction ──→ 64³ occupancy (shape target) + multi-view reference sheet
  │
  ├─ 2. Agent construction ──────→ 64³ part voxels (incl. hidden / interior structure) + part graph
  │     plan → audit → build part by part → review / repair
  │
  ├─ 3. TRELLIS refinement ──────→ refined structure + one shared SLat
  │     partial SS re-denoising (3 seeds) → part protection → label transfer → SLat sampling
  │
  ├─ 4. Part mesh decoding ──────→ one closed mesh per part
  │     fused decoding: whole surface + each part's own decode + part region
  │
  ├─ 5. Seed selection ──────────→ a Reviewer model picks the best of the 3 refinements
  │
  └─ 6. Texture ─────────────────→ whole-object Gaussian decode + one bake + split per part
```

## 1. TRELLIS reconstruction (shape target)

TRELLIS 1 (image-large) samples a sparse structure from the input image (seed 42), giving a 64³ occupancy.
Its Gaussian decode is rendered from 8 orbit views and 1 top view as a reference sheet. The occupancy is
the Agent's **voxel target**: the Agent first states which way the object faces, and the target is turned
about the vertical axis in exact 90° steps into the Agent frame (object front towards −Y).

## 2. Agent construction

The Agent (default: Claude Opus 5.5, reasoning effort medium) edits a 64³ voxel canvas directly, in four stages.

**Planning.** From the input image the Planner writes a part graph. Each part has an id, a semantic name,
a parent, a function, a motion relative to its parent (fixed, sliding, rotating), a full bounding box, a
geometry description, its connections and the openings that must stay empty. A part's box is the **full
extent of the part as a standalone object**, including portions hidden by or inside other parts: the drawer
box inside a cabinet, the hidden half of a wheel, a neck that runs into the torso.

**Audit.** A separate audit call checks the decomposition (up to 2 rounds); a rejected plan is re-planned
with the audit's feedback.

**Building.** The Builder is called once per part with the tools `apply_voxel_edits` and
`inspect_voxel_state`, at most 15 edit operations per call:

- free-form: `polygon` (planar polygon extruded along its normal), `brush`, `ellipsoid`, `move`, `clear`,
  in `add`, `erase` or `intersect` mode;
- voxel-target operations: `target_fill` (fill the solid reconstruction inside a box), `target_shell`
  (only its outer layers, for the walls of hollow parts) and `target_trim` (remove voxels of a part that lie
  more than a few cells from the reconstruction).

Building rules:

- **Complete parts.** Each part is built as the complete object it would be if detached, including what the
  image does not show.
- **Functional interiors.** Moving parts get the interior they need: a box behind every drawer front, an
  opening and cavity behind every door or lid. The space a part slides or swings through stays empty.
  Walls are at least 2 cells thick.
- **Detail ownership.** Every voxel belongs to exactly one part. A voxel several parts share goes to the
  more detailed part: a child over its parent, otherwise the part with the smaller planned box. The parent
  is carved around the detail automatically, so the seam follows the detail's own shape. `target_fill` and
  `target_shell` settle shared cells by this priority directly, whatever the order of drawing.
- **Tight fills.** Each part is filled with several boxes that follow its shape (one per limb segment, side
  or tier), whose edges match where the part ends in the image.
- **One connected piece.** Each part must be one face-connected solid. A part left in several pieces is sent
  back to the Builder; leftover fragments are then merged into the neighbouring part.

**Review and repair.** Each round renders multi-view previews of the canvas plus a comparison with the voxel
target (grey: matching, red: missing, blue: extra). The Reviewer lists problems against the input image and
this comparison; the Builder fixes them, for at most 2 repair rounds. Every round is scored by its fit to the
voxel target. A round that lowers the fit is rolled back to the best round, and the failed change is reported
to the next Reviewer and Builder. The fit only compares the outer layer, so interior cavities and overlaps
between parts do not affect it.

Outputs: `dense_parts.npz` (one 64³ volume per part) and `part_graph.json`.

## 3. TRELLIS refinement

**Partial SS re-denoising.** The union of all part voxels is encoded with the TRELLIS SS-VAE, noised to
t = 0.65 and denoised for 12 steps conditioned on the input image (cfg 5.0 on [t/2, t]), then decoded to a
refined 64³ structure. Refinement keeps the structure the Agent built while fixing proportions and adding
surface detail. The same coarse model is refined with 3 seeds.

**Part protection** (`surface`). After refinement, every voxel removed from a small part (under 5 % of all
voxels) is restored. A large part may only lose cells on the outermost layer of the object (refinement rounds
outer corners); voxels removed deeper inside (holes, thinning, seams) are restored. Refinement can add cells
and reshape the surface but never erodes the part structure the Agent built.

**Label transfer.** Each refined cell keeps the Agent's part ownership; cells added by refinement are assigned
by region growing from neighbouring parts. In practice over 93 % of the cells come straight from the Agent.

**Shared SLat.** One structured latent (SLat) is sampled on the whole refined structure, conditioned on the
input image. All parts share it, so they stay consistent with each other in geometry and appearance.

## 4. Part mesh decoding (fused decoding)

Each part's mesh combines three fields:

```
sdf_i = max( min(sdf_whole, sdf_own_i),  sdf_region_i − dilate )
```

- `sdf_whole`: the surface decoded from the whole SLat, a continuous, seamless visible shape;
- `sdf_own_i`: the decode of part *i*'s slice of the SLat alone, which keeps hidden structure the whole decode
  drops (e.g. drawer boxes inside a closed cabinet);
- `sdf_region_i`: part *i*'s region, i.e. its labelled cells plus the voxels the Agent built for it
  (including hidden ones), smoothed and dilated by 1.5 cells of the 256³ grid.

On the visible shape, a part takes the whole surface directly, so neighbouring parts meet without gaps. Where
the region boundary cuts through solid material (contact faces between parts, the back of a door), the region
closes the part. Every part is therefore one closed mesh whose visible portion matches the whole reconstruction
and whose interior comes from the Agent.

## 5. Seed selection

The 3 refinements are decoded; for each, an assembled render and an exploded render are made, and the number
of closed parts, of parts broken into several pieces and the share of Agent voxels lost are counted. A Reviewer
model picks the best candidate from the three, shown shuffled as A/B/C.

## 6. Texture (whole-object bake)

The TRELLIS Gaussian decoder decodes the whole SLat once and is rendered from 100 views (1024²). All part meshes
are joined into one mesh, one shared UV atlas (2048²) is unwrapped, and TRELLIS's native `bake_texture` bakes it
in one pass; the atlas is then split back per part by face ownership. Faces hidden by other parts and unseen in
every view (e.g. the sides of a closed drawer) are filled with the dominant colour of the part's visible area.
All parts share one texture, so colour is continuous across part boundaries.

## Outputs

- `coarse/`: everything from the Agent stage (plan, audit, every build and review round, API logs,
  `target_rounds.json`, `dense_parts.npz`)
- `refined_s1..3/`, `selection.json`, `refined` (link to the selected refinement)
  - `refined/objs/<i>/<i>.obj`: part meshes; `refined/part_index.json`: part index
- `textured/assembly_textured.glb`: textured assembly; `textured/parts/<i>/textured.glb`: per part
- `textured/preview.png`: texture preview
- `parts.png`: parts in distinct colours (21-colour Kelly palette, neighbouring parts get the most different colours)

## Main parameters

| Stage | Parameter | Value |
| --- | --- | --- |
| Reconstruction | TRELLIS model / seed | TRELLIS-image-large / 42 |
| Agent | model / reasoning effort | Claude Opus 5.5 / medium |
| Agent | audit rounds / repair rounds | 2 / 2 |
| Agent | build requests per part / requests per repair round | 10 / 20 |
| Refinement | noise time t / steps / cfg | 0.65 / 12 / 5.0 |
| Refinement | seeds | 3 |
| Refinement | part protection / small-part threshold | surface / 5 % |
| Decoding | region smoothing σ / dilation | 2.0 / 1.5 (256³ cells) |
| Texture | views / render resolution / texture size | 100 / 1024 / 2048 |
